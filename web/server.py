"""FastAPI backend for VideoBlur: manages workspace videos, serial job queue, and frame API."""

from __future__ import annotations

import json
import os
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles

import config
from core.tracks_io import load_tracks, save_tracks_atomic
from core.video_io import check_blur_metadata, extract_frame_jpeg, probe_video
from web.watchdog import start_watchdog

VIDEO_EXTS = frozenset({".mp4", ".mov", ".mkv", ".webm", ".avi"})
SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
PROGRESS_RE = re.compile(r"PROGRESS\s+(\d+)/(\d+)")

STATIC_DIR = Path(__file__).resolve().parent / "static"
INPUTS_DIR = config.WORKSPACE_DIR / "inputs"
TRACKS_DIR = config.WORKSPACE_DIR / "tracks"
OUTPUTS_DIR = config.WORKSPACE_DIR / "outputs"
QUEUE_FILE = config.WORKSPACE_DIR / "queue.json"

MAX_UPLOAD_BYTES = int(os.environ.get("PLATE_MAX_UPLOAD_MB", "2048")) * 1024 * 1024
JOB_TIMEOUT_SEC = int(os.environ.get("PLATE_JOB_TIMEOUT_SEC", "3600"))
AUTH_TOKEN = (os.environ.get("PLATE_AUTH_TOKEN") or "").strip()


def _ensure_dirs() -> None:
    for d in (config.WORKSPACE_DIR, INPUTS_DIR, TRACKS_DIR, OUTPUTS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def _require_auth(request: Request) -> None:
    if not AUTH_TOKEN:
        return
    auth = request.headers.get("Authorization", "")
    token = auth.removeprefix("Bearer ").strip() if auth.startswith("Bearer ") else ""
    if not token:
        token = request.query_params.get("token", "").strip()
    if token != AUTH_TOKEN:
        raise HTTPException(status_code=401, detail="Unauthorized")


def _safe_video_id(video_id: str) -> str:
    if not SAFE_ID_RE.match(video_id) or ".." in video_id:
        raise HTTPException(status_code=400, detail="Invalid video_id")
    return video_id


def _resolve_input_video(video_id: str) -> Path:
    vid = _safe_video_id(video_id)
    for ext in VIDEO_EXTS:
        candidate = (INPUTS_DIR / f"{vid}{ext}").resolve()
        if candidate.parent == INPUTS_DIR.resolve() and candidate.is_file():
            return candidate
    # Also allow video_id with extension directly
    direct = (INPUTS_DIR / vid).resolve()
    if direct.parent == INPUTS_DIR.resolve() and direct.is_file():
        return direct
    raise HTTPException(status_code=404, detail=f"Video not found: {vid}")


def _tracks_path(video_id: str) -> Path:
    vid = _safe_video_id(video_id)
    stem = Path(vid).stem if Path(vid).suffix.lower() in VIDEO_EXTS else vid
    p = (TRACKS_DIR / f"{stem}.tracks.json").resolve()
    if p.parent != TRACKS_DIR.resolve():
        raise HTTPException(status_code=400, detail="Invalid tracks path")
    return p


def _raw_detections_path(video_id: str) -> Path:
    vid = _safe_video_id(video_id)
    stem = Path(vid).stem if Path(vid).suffix.lower() in VIDEO_EXTS else vid
    p = (TRACKS_DIR / f"{stem}.raw_detections.json").resolve()
    if p.parent != TRACKS_DIR.resolve():
        raise HTTPException(status_code=400, detail="Invalid raw detections path")
    return p


def _output_path(video_id: str) -> Path:
    vid = _safe_video_id(video_id)
    stem = Path(vid).stem if Path(vid).suffix.lower() in VIDEO_EXTS else vid
    p = (OUTPUTS_DIR / f"{stem}_blurred.mp4").resolve()
    if p.parent != OUTPUTS_DIR.resolve():
        raise HTTPException(status_code=400, detail="Invalid output path")
    return p


class JobManager:
    """Thread-safe, disk-persisted serial subprocess queue for Pass 1 & Pass 2."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._q: queue.Queue[str] = queue.Queue()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._active_proc: subprocess.Popen[bytes] | None = None
        self._active_job_id: str | None = None
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None

    def _save_state(self) -> None:
        _ensure_dirs()
        fd, tmp = tempfile.mkstemp(prefix=".queue.", suffix=".tmp", dir=str(config.WORKSPACE_DIR))
        tmp_path = Path(tmp)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(list(self._jobs.values()), f, indent=2)
                f.flush()
            os.replace(str(tmp_path), str(QUEUE_FILE))
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

    def start(self) -> None:
        _ensure_dirs()
        if QUEUE_FILE.exists():
            try:
                saved = json.loads(QUEUE_FILE.read_text(encoding="utf-8"))
                for job in saved:
                    if job.get("status") == "running":
                        job["status"] = "pending"
                        job["message"] = "Re-queued after restart"
                    self._jobs[job["id"]] = job
                    if job.get("status") == "pending":
                        self._q.put(job["id"])
                self._save_state()
            except Exception:
                pass
        self._worker = threading.Thread(target=self._run_loop, name="job-worker", daemon=True)
        self._worker.start()

    def stop_active_on_wake(self) -> None:
        with self._lock:
            proc = self._active_proc
            jid = self._active_job_id
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
            if jid and jid in self._jobs:
                job = self._jobs[jid]
                if job.get("kind") == "render":
                    out = _output_path(job["video_id"])
                    out.unlink(missing_ok=True)
                job["status"] = "pending"
                job["message"] = "Interrupted by sleep/wake; marked for retry"
                self._save_state()

    def enqueue(
        self, kind: str, video_id: str, extra: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        job_id = uuid.uuid4().hex[:12]
        job = {
            "id": job_id,
            "kind": kind,
            "video_id": video_id,
            "status": "pending",
            "progress": 0,
            "total": 0,
            "message": "Queued",
            "created_at": time.time(),
            "extra": extra or {},
        }
        with self._lock:
            self._jobs[job_id] = job
            self._save_state()
            self._q.put(job_id)
        return dict(job)

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            return sorted(self._jobs.values(), key=lambda j: j["created_at"], reverse=True)

    def cancel(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                raise HTTPException(status_code=404, detail="Job not found")
            if job["status"] == "pending":
                job["status"] = "cancelled"
                job["message"] = "Cancelled"
                self._save_state()
            elif job["status"] == "running" and self._active_job_id == job_id:
                if self._active_proc and self._active_proc.poll() is None:
                    self._active_proc.terminate()
                job["status"] = "cancelled"
                job["message"] = "Cancelled by user"
                self._save_state()
            return dict(job)

    def cancel_all(self) -> int:
        cancelled = 0
        with self._lock:
            for job in self._jobs.values():
                if job["status"] in ("pending", "running"):
                    job["status"] = "cancelled"
                    job["message"] = "Stopped by user (Stop All)"
                    cancelled += 1
            if self._active_proc and self._active_proc.poll() is None:
                self._active_proc.terminate()
            self._save_state()
        return cancelled

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                job_id = self._q.get(timeout=1.0)
            except queue.Empty:
                continue

            with self._lock:
                job = self._jobs.get(job_id)
                if not job or job["status"] != "pending":
                    continue
                job["status"] = "running"
                job["started_at"] = time.time()
                job["message"] = "Running"
                self._save_state()
                print(f"[job] START {job['kind']} {job['video_id']} (id={job_id})", flush=True)

            try:
                self._execute_job(job_id)
            except Exception as exc:
                with self._lock:
                    if self._jobs[job_id]["status"] != "cancelled":
                        self._jobs[job_id]["status"] = "failed"
                        self._jobs[job_id]["finished_at"] = time.time()
                        self._jobs[job_id]["message"] = str(exc)
                        self._save_state()
                        print(
                            f"[job] FAIL {self._jobs[job_id]['kind']} "
                            f"{self._jobs[job_id]['video_id']}: {exc}",
                            flush=True,
                        )

    def _execute_job(self, job_id: str) -> None:
        job = self._jobs[job_id]
        vid = job["video_id"]
        in_path = _resolve_input_video(vid)
        tr_path = _tracks_path(vid)
        out_path = _output_path(vid)

        if job["kind"] == "detect":
            targets = ",".join(job["extra"].get("targets") or ["plate"])
            cmd = [
                sys.executable,
                "-m",
                "core.pass1_detect",
                "--input",
                str(in_path),
                "--tracks",
                str(tr_path),
                "--targets",
                targets,
            ]
        elif job["kind"] == "render":
            if not tr_path.exists():
                raise RuntimeError("tracks.json not found; run detect first")
            cmd = [
                sys.executable,
                "-m",
                "core.pass2_render",
                "--input",
                str(in_path),
                "--tracks",
                str(tr_path),
                "--output",
                str(out_path),
            ]
        else:
            raise RuntimeError(f"Unknown job kind: {job['kind']}")

        proc = subprocess.Popen(
            cmd,
            cwd=str(config.ROOT_DIR),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        with self._lock:
            self._active_proc = proc
            self._active_job_id = job_id

        deadline = time.time() + JOB_TIMEOUT_SEC
        last_line = ""
        try:
            assert proc.stdout is not None
            for raw_line in proc.stdout:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if line:
                    last_line = line
                m = PROGRESS_RE.search(line)
                if m:
                    with self._lock:
                        self._jobs[job_id]["progress"] = int(m.group(1))
                        self._jobs[job_id]["total"] = int(m.group(2))
                if time.time() > deadline:
                    proc.kill()
                    raise RuntimeError(f"Job timed out after {JOB_TIMEOUT_SEC}s")
            rc = proc.wait()
        finally:
            with self._lock:
                self._active_proc = None
                self._active_job_id = None

        with self._lock:
            if self._jobs[job_id]["status"] == "cancelled":
                if job["kind"] == "render":
                    out_path.with_name(f".{out_path.stem}.rendering{out_path.suffix}").unlink(
                        missing_ok=True
                    )
                self._jobs[job_id]["finished_at"] = time.time()
                self._save_state()
                print(f"[job] CANCELLED {job['kind']} {vid}", flush=True)
                return
            if rc != 0:
                if job["kind"] == "render":
                    out_path.with_name(f".{out_path.stem}.rendering{out_path.suffix}").unlink(
                        missing_ok=True
                    )
                raise RuntimeError(f"Process exited with code {rc}: {last_line}")
            self._jobs[job_id]["status"] = "completed"
            self._jobs[job_id]["finished_at"] = time.time()
            self._jobs[job_id]["message"] = last_line or "Completed"
            self._save_state()
            print(f"[job] DONE {job['kind']} {vid}: {last_line}", flush=True)


jobs = JobManager()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _ensure_dirs()
    jobs.start()
    start_watchdog(on_wake=jobs.stop_active_on_wake)
    yield


app = FastAPI(title="VideoBlur Studio", lifespan=lifespan)
if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
def index_page() -> HTMLResponse:
    return HTMLResponse((STATIC_DIR / "index.html").read_text(encoding="utf-8"))


@app.get("/editor", response_class=HTMLResponse)
def editor_page() -> HTMLResponse:
    return HTMLResponse((STATIC_DIR / "editor.html").read_text(encoding="utf-8"))


@app.get("/api/videos", dependencies=[Depends(_require_auth)])
def list_videos() -> list[dict[str, Any]]:
    _ensure_dirs()
    items: list[dict[str, Any]] = []
    all_jobs = jobs.list_jobs()
    for p in sorted(INPUTS_DIR.iterdir()):
        if not p.is_file() or p.suffix.lower() not in VIDEO_EXTS:
            continue
        vid = p.stem
        tr_path = _tracks_path(vid)
        out_path = _output_path(vid)

        meta: dict[str, Any] = {}
        try:
            info = probe_video(p)
            meta = {
                "width": info.width,
                "height": info.height,
                "fps": info.fps,
                "total_frames": info.total_frames,
                "duration": info.duration,
            }
        except Exception:
            pass

        needs_review = False
        track_count = 0
        if tr_path.exists():
            try:
                tr = load_tracks(tr_path)
                needs_review = bool(tr.get("needs_review", False))
                track_count = len(tr.get("tracks", []))
            except Exception:
                pass

        blurred = False
        if out_path.exists():
            try:
                blurred = bool(check_blur_metadata(out_path).get("blurred"))
            except Exception:
                blurred = True

        tracks_mtime = tr_path.stat().st_mtime if tr_path.exists() else None
        output_mtime = out_path.stat().st_mtime if out_path.exists() else None
        output_stale = bool(
            tracks_mtime is not None and output_mtime is not None and tracks_mtime > output_mtime
        )

        latest_job = next((j for j in all_jobs if j["video_id"] == vid), None)
        items.append(
            {
                "id": vid,
                "filename": p.name,
                **meta,
                "has_tracks": tr_path.exists(),
                "tracks_mtime": tracks_mtime,
                "track_count": track_count,
                "needs_review": needs_review,
                "blurred": blurred,
                "has_output": out_path.exists(),
                "output_mtime": output_mtime,
                "output_stale": output_stale,
                "latest_job": latest_job,
            }
        )
    return items


@app.post("/api/videos/upload", dependencies=[Depends(_require_auth)])
async def upload_video(file: UploadFile) -> dict[str, Any]:
    _ensure_dirs()
    raw_name = Path(file.filename or "video.mp4").name
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw_name)
    if Path(safe_name).suffix.lower() not in VIDEO_EXTS:
        raise HTTPException(status_code=400, detail="Unsupported video extension")
    dest = (INPUTS_DIR / safe_name).resolve()
    if dest.parent != INPUTS_DIR.resolve():
        raise HTTPException(status_code=400, detail="Invalid filename")

    total = 0
    with dest.open("wb") as out:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > MAX_UPLOAD_BYTES:
                out.close()
                dest.unlink(missing_ok=True)
                raise HTTPException(status_code=413, detail="File too large")
            out.write(chunk)
    return {"id": dest.stem, "filename": dest.name, "bytes": total}


@app.post("/api/videos/{video_id}/detect", dependencies=[Depends(_require_auth)])
def trigger_detect(video_id: str, targets: str = "plate") -> dict[str, Any]:
    _resolve_input_video(video_id)
    target_list = [t.strip() for t in targets.split(",") if t.strip()]
    return jobs.enqueue("detect", _safe_video_id(video_id), {"targets": target_list})


@app.get("/api/videos/{video_id}/tracks", dependencies=[Depends(_require_auth)])
def get_tracks(video_id: str) -> dict[str, Any]:
    in_path = _resolve_input_video(video_id)
    tr_path = _tracks_path(video_id)
    if tr_path.exists():
        return load_tracks(tr_path)
    info = probe_video(in_path)
    return {
        "version": 2,
        "video_file": in_path.name,
        "width": info.width,
        "height": info.height,
        "fps": info.fps,
        "total_frames": info.total_frames,
        "enabled_targets": ["plate"],
        "needs_review": False,
        "review_reasons": [],
        "tracks": [],
        "vehicle_tracks": [],
    }


@app.put("/api/videos/{video_id}/tracks", dependencies=[Depends(_require_auth)])
def put_tracks(video_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    _resolve_input_video(video_id)
    tr_path = _tracks_path(video_id)
    save_tracks_atomic(tr_path, payload)
    return load_tracks(tr_path)


@app.get("/api/videos/{video_id}/raw-detections", dependencies=[Depends(_require_auth)])
def get_raw_detections(video_id: str) -> dict[str, Any]:
    _resolve_input_video(video_id)
    rp = _raw_detections_path(video_id)
    if rp.is_file():
        return json.loads(rp.read_text(encoding="utf-8"))
    return {"frames": {}}


@app.post("/api/videos/{video_id}/render", dependencies=[Depends(_require_auth)])
def trigger_render(video_id: str) -> dict[str, Any]:
    _resolve_input_video(video_id)
    return jobs.enqueue("render", _safe_video_id(video_id))


@app.get("/api/videos/{video_id}/frame", dependencies=[Depends(_require_auth)])
def get_frame(video_id: str, idx: int = Query(..., ge=0)) -> Response:
    in_path = _resolve_input_video(video_id)
    info = probe_video(in_path)
    jpeg = extract_frame_jpeg(in_path, frame_idx=idx, fps=info.fps)
    return Response(content=jpeg, media_type="image/jpeg")


@app.get("/api/videos/{video_id}/stream", dependencies=[Depends(_require_auth)])
def stream_input_video(video_id: str) -> FileResponse:
    in_path = _resolve_input_video(video_id)
    return FileResponse(path=str(in_path), media_type="video/mp4")


@app.get("/api/videos/{video_id}/output", dependencies=[Depends(_require_auth)])
def stream_output_video(video_id: str) -> FileResponse:
    out_path = _output_path(video_id)
    if not out_path.is_file():
        raise HTTPException(status_code=404, detail="Output not rendered yet")
    return FileResponse(path=str(out_path), media_type="video/mp4", filename=out_path.name)


@app.get("/api/jobs", dependencies=[Depends(_require_auth)])
def list_all_jobs() -> list[dict[str, Any]]:
    return jobs.list_jobs()


@app.post("/api/jobs/{job_id}/cancel", dependencies=[Depends(_require_auth)])
def cancel_job(job_id: str) -> dict[str, Any]:
    return jobs.cancel(job_id)


@app.post("/api/jobs/cancel-all", dependencies=[Depends(_require_auth)])
def cancel_all_jobs() -> dict[str, int]:
    return {"cancelled": jobs.cancel_all()}
