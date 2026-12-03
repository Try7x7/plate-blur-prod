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
from pydantic import BaseModel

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

_PROBE_CACHE: dict[tuple[str, int, int], dict[str, Any]] = {}
_BLUR_CACHE: dict[tuple[str, int, int], bool] = {}


class BatchVideoRequest(BaseModel):
    video_ids: list[str]


class BatchJobsRequest(BaseModel):
    video_ids: list[str] | None = None
    mode: str = "pipeline"  # pipeline | unfinished | detect | render
    targets: list[str] | None = None


def _cached_probe(path: Path) -> dict[str, Any]:
    try:
        st = path.stat()
    except OSError:
        return {}
    key = (str(path), st.st_mtime_ns, st.st_size)
    cached = _PROBE_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        info = probe_video(path)
        meta = {
            "width": info.width,
            "height": info.height,
            "fps": info.fps,
            "total_frames": info.total_frames,
            "duration": info.duration,
        }
        _PROBE_CACHE[key] = meta
        return meta
    except Exception:
        return {}


def _cached_blur_flag(path: Path) -> bool:
    try:
        st = path.stat()
    except OSError:
        return False
    key = (str(path), st.st_mtime_ns, st.st_size)
    cached = _BLUR_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        val = bool(check_blur_metadata(path).get("blurred"))
    except Exception:
        val = True
    _BLUR_CACHE[key] = val
    return val


def _terminate_proc_safely(proc: subprocess.Popen[bytes] | None) -> None:
    """Cross-platform graceful terminate -> wait -> kill to release file handles."""
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.terminate()
    except Exception:
        pass
    try:
        proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
            proc.wait(timeout=2)
        except Exception:
            pass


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

    def _find_active_duplicate(self, kind: str, video_id: str) -> dict[str, Any] | None:
        """Return an existing pending/running job for the same video_id covering `kind`."""
        for job in self._jobs.values():
            if job["video_id"] != video_id or job["status"] not in ("pending", "running"):
                continue
            if job["kind"] == kind or job["kind"] == "pipeline":
                return job
        return None

    def enqueue(
        self, kind: str, video_id: str, extra: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        with self._lock:
            existing = self._find_active_duplicate(kind, video_id)
            if existing is not None:
                res = dict(existing)
                res["deduplicated"] = True
                return res
            job_id = uuid.uuid4().hex[:12]
            job = {
                "id": job_id,
                "kind": kind,
                "video_id": video_id,
                "status": "pending",
                "stage": "",
                "progress": 0,
                "total": 0,
                "message": "Queued",
                "created_at": time.time(),
                "extra": extra or {},
            }
            self._jobs[job_id] = job
            self._save_state()
            self._q.put(job_id)
            return dict(job)

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            return sorted(self._jobs.values(), key=lambda j: j["created_at"], reverse=True)

    def cancel(self, job_id: str) -> dict[str, Any]:
        proc_to_stop: subprocess.Popen[bytes] | None = None
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                raise HTTPException(status_code=404, detail="Job not found")
            if job["status"] == "pending":
                job["status"] = "cancelled"
                job["finished_at"] = time.time()
                job["message"] = "Cancelled"
                self._save_state()
            elif job["status"] == "running" and self._active_job_id == job_id:
                proc_to_stop = self._active_proc
                job["status"] = "cancelled"
                job["finished_at"] = time.time()
                job["message"] = "Cancelled by user"
                self._save_state()
            res = dict(job)
        if proc_to_stop is not None:
            _terminate_proc_safely(proc_to_stop)
        return res

    def cancel_for_video(self, video_id: str, remove_history: bool = False) -> int:
        """Cancel all pending/running jobs for a video and wait for active subprocess exit."""
        cancelled = 0
        proc_to_stop: subprocess.Popen[bytes] | None = None
        with self._lock:
            for jid, job in list(self._jobs.items()):
                if job["video_id"] != video_id:
                    continue
                if job["status"] in ("pending", "running"):
                    if job["status"] == "running" and self._active_job_id == jid:
                        proc_to_stop = self._active_proc
                    job["status"] = "cancelled"
                    job["finished_at"] = time.time()
                    job["message"] = "Cancelled before file cleanup"
                    cancelled += 1
            self._save_state()
        if proc_to_stop is not None:
            _terminate_proc_safely(proc_to_stop)
        if remove_history:
            with self._lock:
                for jid in [k for k, v in self._jobs.items() if v["video_id"] == video_id]:
                    self._jobs.pop(jid, None)
                self._save_state()
        return cancelled

    def delete_job(self, job_id: str) -> dict[str, Any]:
        proc_to_stop: subprocess.Popen[bytes] | None = None
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                raise HTTPException(status_code=404, detail="Job not found")
            if job["status"] == "running" and self._active_job_id == job_id:
                proc_to_stop = self._active_proc
            job["status"] = "cancelled"
            self._save_state()
        if proc_to_stop is not None:
            _terminate_proc_safely(proc_to_stop)
        with self._lock:
            removed = self._jobs.pop(job_id, None)
            self._save_state()
        return dict(removed) if removed else {"id": job_id}

    def clear_finished(self) -> int:
        with self._lock:
            to_del = [
                jid
                for jid, job in self._jobs.items()
                if job["status"] in ("completed", "failed", "cancelled")
            ]
            for jid in to_del:
                self._jobs.pop(jid, None)
            self._save_state()
            return len(to_del)

    def cancel_all(self) -> int:
        cancelled = 0
        proc_to_stop: subprocess.Popen[bytes] | None = None
        with self._lock:
            for job in self._jobs.values():
                if job["status"] in ("pending", "running"):
                    job["status"] = "cancelled"
                    job["finished_at"] = time.time()
                    job["message"] = "Stopped by user (Stop All)"
                    cancelled += 1
            proc_to_stop = self._active_proc
            self._save_state()
        if proc_to_stop is not None:
            _terminate_proc_safely(proc_to_stop)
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
                    job_obj = self._jobs.get(job_id)
                    if job_obj and job_obj["status"] != "cancelled":
                        job_obj["status"] = "failed"
                        job_obj["stage"] = ""
                        job_obj["finished_at"] = time.time()
                        job_obj["message"] = str(exc)
                        self._save_state()
                        print(
                            f"[job] FAIL {job_obj['kind']} {job_obj['video_id']}: {exc}",
                            flush=True,
                        )

    def _run_subprocess(
        self, job_id: str, cmd: list[str], stage: str = ""
    ) -> tuple[int, str, bool]:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job or job["status"] == "cancelled":
                return 0, "Cancelled", True
            job["stage"] = stage
            job["progress"] = 0
            job["total"] = 0
            if stage:
                job["message"] = stage
            self._save_state()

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
                        if job_id in self._jobs:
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
            cancelled = job_id not in self._jobs or self._jobs[job_id]["status"] == "cancelled"
        return rc, last_line, cancelled

    def _execute_job(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return
            vid = job["video_id"]
            kind = job["kind"]
            targets = ",".join(job["extra"].get("targets") or ["plate"])

        in_path = _resolve_input_video(vid)
        tr_path = _tracks_path(vid)
        out_path = _output_path(vid)
        tmp_render = out_path.with_name(f".{out_path.stem}.rendering{out_path.suffix}")

        detect_cmd = [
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
        render_cmd = [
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

        if kind == "detect":
            steps = [("检测中", detect_cmd, False)]
        elif kind == "render":
            if not tr_path.exists():
                raise RuntimeError("tracks.json not found; run detect first")
            steps = [("渲染中", render_cmd, True)]
        elif kind == "pipeline":
            steps = [("1/2 检测中", detect_cmd, False), ("2/2 渲染中", render_cmd, True)]
        else:
            raise RuntimeError(f"Unknown job kind: {kind}")

        last_line = ""
        for stage, cmd, is_render in steps:
            if is_render and not tr_path.exists():
                raise RuntimeError("tracks.json not found; detect step produced no tracks")
            rc, last_line, cancelled = self._run_subprocess(job_id, cmd, stage=stage)
            if cancelled:
                if is_render:
                    tmp_render.unlink(missing_ok=True)
                with self._lock:
                    if job_id in self._jobs:
                        self._jobs[job_id]["finished_at"] = time.time()
                        self._save_state()
                print(f"[job] CANCELLED {kind} {vid}", flush=True)
                return
            if rc != 0:
                if is_render:
                    tmp_render.unlink(missing_ok=True)
                raise RuntimeError(f"Process exited with code {rc}: {last_line}")

        with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id]["status"] = "completed"
                self._jobs[job_id]["stage"] = ""
                self._jobs[job_id]["finished_at"] = time.time()
                self._jobs[job_id]["message"] = last_line or "Completed"
                self._save_state()
                print(f"[job] DONE {kind} {vid}: {last_line}", flush=True)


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


def _delete_video_files(video_id: str, remove_input: bool) -> dict[str, Any]:
    """Safely stop active jobs and remove artifacts (and input video if remove_input=True)."""
    in_path = _resolve_input_video(video_id)
    vid = in_path.stem
    tr_path = _tracks_path(vid)
    raw_path = _raw_detections_path(vid)
    out_path = _output_path(vid)
    tmp_render = out_path.with_name(f".{out_path.stem}.rendering{out_path.suffix}")

    cancelled = jobs.cancel_for_video(vid, remove_history=remove_input)

    removed: list[str] = []
    targets = [tr_path, raw_path, out_path, tmp_render]
    if remove_input:
        targets.append(in_path)
    for p in targets:
        if p.exists():
            p.unlink(missing_ok=True)
            removed.append(p.name)

    return {"id": vid, "cancelled_jobs": cancelled, "removed": removed}


def _video_status_snapshot(
    p: Path,
    all_jobs: list[dict[str, Any]],
    pending_order: dict[str, int],
) -> dict[str, Any]:
    vid = p.stem
    tr_path = _tracks_path(vid)
    out_path = _output_path(vid)

    meta = _cached_probe(p)

    needs_review = False
    track_count = 0
    if tr_path.exists():
        try:
            tr = load_tracks(tr_path)
            needs_review = bool(tr.get("needs_review", False))
            track_count = len(tr.get("tracks", []))
        except Exception:
            pass

    blurred = _cached_blur_flag(out_path) if out_path.exists() else False

    tracks_mtime = tr_path.stat().st_mtime if tr_path.exists() else None
    output_mtime = out_path.stat().st_mtime if out_path.exists() else None
    input_mtime = p.stat().st_mtime if p.exists() else None
    file_size = p.stat().st_size if p.exists() else 0
    output_stale = bool(
        tracks_mtime is not None and output_mtime is not None and tracks_mtime > output_mtime
    )

    vid_jobs = [j for j in all_jobs if j["video_id"] == vid]
    latest_job = vid_jobs[0] if vid_jobs else None
    active_job = next((j for j in vid_jobs if j["status"] == "running"), None)
    if active_job is None:
        active_job = next((j for j in vid_jobs if j["status"] == "pending"), None)
    queue_pos = pending_order.get(active_job["id"]) if active_job else None

    return {
        "id": vid,
        "filename": p.name,
        "file_size": file_size,
        "input_mtime": input_mtime,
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
        "active_job": active_job,
        "queue_position": queue_pos,
    }


@app.get("/api/videos", dependencies=[Depends(_require_auth)])
def list_videos() -> list[dict[str, Any]]:
    _ensure_dirs()
    all_jobs = jobs.list_jobs()
    pending_jobs = sorted(
        (j for j in all_jobs if j["status"] == "pending"),
        key=lambda j: j["created_at"],
    )
    pending_order = {j["id"]: idx + 1 for idx, j in enumerate(pending_jobs)}

    items: list[dict[str, Any]] = []
    for p in sorted(INPUTS_DIR.iterdir()):
        if not p.is_file() or p.suffix.lower() not in VIDEO_EXTS:
            continue
        items.append(_video_status_snapshot(p, all_jobs, pending_order))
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


@app.delete("/api/videos/{video_id}", dependencies=[Depends(_require_auth)])
def delete_video(video_id: str) -> dict[str, Any]:
    return _delete_video_files(video_id, remove_input=True)


@app.post("/api/videos/batch-delete", dependencies=[Depends(_require_auth)])
def batch_delete_videos(req: BatchVideoRequest) -> dict[str, Any]:
    deleted: list[str] = []
    errors: list[dict[str, str]] = []
    for vid in req.video_ids:
        try:
            res = _delete_video_files(vid, remove_input=True)
            deleted.append(res["id"])
        except HTTPException as exc:
            errors.append({"id": vid, "error": str(exc.detail)})
    return {"deleted": deleted, "count": len(deleted), "errors": errors}


@app.post("/api/videos/{video_id}/reset", dependencies=[Depends(_require_auth)])
def reset_video_status(video_id: str) -> dict[str, Any]:
    return _delete_video_files(video_id, remove_input=False)


@app.post("/api/videos/batch-reset", dependencies=[Depends(_require_auth)])
def batch_reset_videos(req: BatchVideoRequest) -> dict[str, Any]:
    reset_ids: list[str] = []
    errors: list[dict[str, str]] = []
    for vid in req.video_ids:
        try:
            res = _delete_video_files(vid, remove_input=False)
            reset_ids.append(res["id"])
        except HTTPException as exc:
            errors.append({"id": vid, "error": str(exc.detail)})
    return {"reset": reset_ids, "count": len(reset_ids), "errors": errors}


@app.get("/api/jobs", dependencies=[Depends(_require_auth)])
def list_all_jobs() -> list[dict[str, Any]]:
    return jobs.list_jobs()


@app.post("/api/jobs/batch", dependencies=[Depends(_require_auth)])
def batch_enqueue_jobs(req: BatchJobsRequest) -> dict[str, Any]:
    _ensure_dirs()
    mode = req.mode.strip().lower()
    if mode not in ("pipeline", "unfinished", "detect", "render"):
        raise HTTPException(status_code=400, detail=f"Unsupported batch mode: {mode}")

    target_list = req.targets or ["plate"]
    if req.video_ids is None:
        video_paths = [
            p
            for p in sorted(INPUTS_DIR.iterdir())
            if p.is_file() and p.suffix.lower() in VIDEO_EXTS
        ]
        target_ids = [p.stem for p in video_paths]
    else:
        target_ids = []
        for vid in req.video_ids:
            in_path = _resolve_input_video(vid)
            target_ids.append(in_path.stem)

    enqueued: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []

    for vid in target_ids:
        tr_path = _tracks_path(vid)
        out_path = _output_path(vid)
        has_tracks = tr_path.exists()
        has_output = out_path.exists()
        output_stale = bool(
            has_tracks and has_output and tr_path.stat().st_mtime > out_path.stat().st_mtime
        )

        if mode == "pipeline":
            kind = "pipeline"
        elif mode == "detect":
            kind = "detect"
        elif mode == "render":
            if not has_tracks:
                skipped.append({"video_id": vid, "reason": "no_tracks"})
                continue
            kind = "render"
        else:  # unfinished
            if not has_tracks:
                kind = "pipeline"
            elif not has_output or output_stale:
                kind = "render"
            else:
                skipped.append({"video_id": vid, "reason": "already_done"})
                continue

        extra = {"targets": target_list} if kind in ("detect", "pipeline") else {}
        job = jobs.enqueue(kind, vid, extra)
        if job.get("deduplicated"):
            skipped.append({"video_id": vid, "reason": "already_active"})
        else:
            enqueued.append(job)

    return {
        "mode": mode,
        "enqueued": enqueued,
        "skipped": skipped,
        "count": len(enqueued),
    }


@app.post("/api/jobs/{job_id}/cancel", dependencies=[Depends(_require_auth)])
def cancel_job(job_id: str) -> dict[str, Any]:
    return jobs.cancel(job_id)


@app.delete("/api/jobs/{job_id}", dependencies=[Depends(_require_auth)])
def delete_job(job_id: str) -> dict[str, Any]:
    return jobs.delete_job(job_id)


@app.post("/api/jobs/clear-finished", dependencies=[Depends(_require_auth)])
def clear_finished_jobs() -> dict[str, int]:
    return {"cleared": jobs.clear_finished()}


@app.post("/api/jobs/cancel-all", dependencies=[Depends(_require_auth)])
def cancel_all_jobs() -> dict[str, int]:
    return {"cancelled": jobs.cancel_all()}
