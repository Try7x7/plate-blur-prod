"""Tests for FastAPI web server (no onnxruntime import, path traversal, task & file APIs)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from fastapi.testclient import TestClient

import web.server as srv


def _setup_isolated_workspace(monkeypatch, tmp_path: Path) -> dict[str, Path]:
    ws = tmp_path / "workspace"
    inputs = ws / "inputs"
    tracks = ws / "tracks"
    outputs = ws / "outputs"
    for d in (ws, inputs, tracks, outputs):
        d.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(srv.config, "WORKSPACE_DIR", ws)
    monkeypatch.setattr(srv, "INPUTS_DIR", inputs)
    monkeypatch.setattr(srv, "TRACKS_DIR", tracks)
    monkeypatch.setattr(srv, "OUTPUTS_DIR", outputs)
    monkeypatch.setattr(srv, "QUEUE_FILE", ws / "queue.json")
    monkeypatch.setattr(srv, "start_watchdog", lambda **_kw: None)
    # Prevent background worker from spawning real pass1/pass2 subprocesses during unit tests
    fresh_jobs = srv.JobManager()
    monkeypatch.setattr(fresh_jobs, "start", lambda: None)
    monkeypatch.setattr(srv, "jobs", fresh_jobs)
    return {"ws": ws, "inputs": inputs, "tracks": tracks, "outputs": outputs}


def test_server_and_pass2_do_not_import_onnxruntime() -> None:
    code = (
        "import sys, web.server, core.pass2_render; "
        "assert 'onnxruntime' not in sys.modules, 'onnxruntime must not be imported'; "
        "assert 'openvino' not in sys.modules, 'openvino must not be imported'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_list_videos_and_reject_path_traversal() -> None:
    with TestClient(srv.app) as client:
        r = client.get("/api/videos")
        assert r.status_code == 200
        assert isinstance(r.json(), list)

        r_bad = client.get("/api/videos/..%2F..%2Fetc/tracks")
        assert r_bad.status_code in (400, 404)

        r_bad2 = client.post("/api/videos/bad$id/detect")
        assert r_bad2.status_code == 400


def test_modular_static_assets_served() -> None:
    with TestClient(srv.app) as client:
        for path in (
            "/",
            "/editor",
            "/static/css/common.css",
            "/static/css/index.css",
            "/static/css/editor.css",
            "/static/js/common.js",
            "/static/js/index.js",
            "/static/js/editor.js",
        ):
            r = client.get(path)
            assert r.status_code == 200, path


def test_delete_and_reset_video_endpoints(monkeypatch, tmp_path: Path) -> None:
    dirs = _setup_isolated_workspace(monkeypatch, tmp_path)
    for name in ("clip_a", "clip_b"):
        (dirs["inputs"] / f"{name}.mp4").write_bytes(b"fake-video")
        (dirs["tracks"] / f"{name}.tracks.json").write_text(
            json.dumps({"version": 2, "tracks": []}), encoding="utf-8"
        )
        (dirs["tracks"] / f"{name}.raw_detections.json").write_text("{}", encoding="utf-8")
        (dirs["outputs"] / f"{name}_blurred.mp4").write_bytes(b"fake-out")

    with TestClient(srv.app) as client:
        # Reset clip_a: keeps input video, clears tracks/raw/output
        r_reset = client.post("/api/videos/clip_a/reset")
        assert r_reset.status_code == 200
        assert (dirs["inputs"] / "clip_a.mp4").exists()
        assert not (dirs["tracks"] / "clip_a.tracks.json").exists()
        assert not (dirs["tracks"] / "clip_a.raw_detections.json").exists()
        assert not (dirs["outputs"] / "clip_a_blurred.mp4").exists()

        # Delete clip_b: removes input video + all artifacts
        r_del = client.delete("/api/videos/clip_b")
        assert r_del.status_code == 200
        assert not (dirs["inputs"] / "clip_b.mp4").exists()
        assert not (dirs["tracks"] / "clip_b.tracks.json").exists()
        assert not (dirs["outputs"] / "clip_b_blurred.mp4").exists()

        # Batch delete remaining clip_a
        r_bdel = client.post("/api/videos/batch-delete", json={"video_ids": ["clip_a"]})
        assert r_bdel.status_code == 200
        assert r_bdel.json()["count"] == 1
        assert not (dirs["inputs"] / "clip_a.mp4").exists()


def test_batch_enqueue_modes_dedupe_and_job_cleanup(monkeypatch, tmp_path: Path) -> None:
    dirs = _setup_isolated_workspace(monkeypatch, tmp_path)
    # v_new: untracked; v_tracked: tracked but unrendered; v_done: tracked & rendered (output newer)
    for name in ("v_new", "v_tracked", "v_done"):
        (dirs["inputs"] / f"{name}.mp4").write_bytes(b"fake-video")
    (dirs["tracks"] / "v_tracked.tracks.json").write_text(
        json.dumps({"version": 2, "tracks": []}), encoding="utf-8"
    )
    (dirs["tracks"] / "v_done.tracks.json").write_text(
        json.dumps({"version": 2, "tracks": []}), encoding="utf-8"
    )
    (dirs["outputs"] / "v_done_blurred.mp4").write_bytes(b"fake-out")

    with TestClient(srv.app) as client:
        # 1. unfinished mode: v_new -> pipeline, v_tracked -> render, v_done -> skipped
        r1 = client.post("/api/jobs/batch", json={"video_ids": None, "mode": "unfinished"})
        assert r1.status_code == 200
        body1 = r1.json()
        assert body1["count"] == 2
        kinds = {j["video_id"]: j["kind"] for j in body1["enqueued"]}
        assert kinds == {"v_new": "pipeline", "v_tracked": "render"}
        assert any(
            s["video_id"] == "v_done" and s["reason"] == "already_done" for s in body1["skipped"]
        )

        # 2. Deduplication: calling again while pending should not duplicate active jobs
        r_dup = client.post("/api/jobs/batch", json={"video_ids": ["v_new"], "mode": "pipeline"})
        assert r_dup.status_code == 200
        assert r_dup.json()["count"] == 0
        assert r_dup.json()["skipped"][0]["reason"] == "already_active"

        # 3. Cancel all + clear finished
        r_stop = client.post("/api/jobs/cancel-all")
        assert r_stop.status_code == 200
        assert r_stop.json()["cancelled"] == 2

        r_clr = client.post("/api/jobs/clear-finished")
        assert r_clr.status_code == 200
        assert r_clr.json()["cleared"] == 2
        assert client.get("/api/jobs").json() == []

        # 4. Default pipeline mode ("全部开始"): enqueues ALL 3 videos including v_done
        r_all = client.post("/api/jobs/batch", json={"video_ids": None, "mode": "pipeline"})
        assert r_all.status_code == 200
        assert r_all.json()["count"] == 3
        assert all(j["kind"] == "pipeline" for j in r_all.json()["enqueued"])

        # 5. Delete single job
        first_jid = r_all.json()["enqueued"][0]["id"]
        r_jdel = client.delete(f"/api/jobs/{first_jid}")
        assert r_jdel.status_code == 200
        assert len(client.get("/api/jobs").json()) == 2
