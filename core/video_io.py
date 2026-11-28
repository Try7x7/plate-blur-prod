"""FFmpeg / FFprobe video I/O, rotation handling, metadata checks, and frame extraction."""

from __future__ import annotations

import json
import os
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path

import config


@dataclass(frozen=True)
class VideoInfo:
    """Probed video stream metadata after rotation & even-dimension normalization."""

    width: int
    height: int
    fps: float
    duration: float
    total_frames: int
    rotation: int


def _parse_fps(rate_str: str | None) -> float:
    if not rate_str or rate_str in ("0/0", "N/A"):
        return 0.0
    try:
        if "/" in rate_str:
            num, den = rate_str.split("/", 1)
            den_f = float(den)
            return float(num) / den_f if den_f != 0 else 0.0
        return float(rate_str)
    except ValueError:
        return 0.0


def probe_video(input_path: str | Path) -> VideoInfo:
    """Probe video dimensions (rotation-corrected & even), stable FPS, and duration."""
    ffprobe = config.resolve_binary("ffprobe")
    cmd = [
        ffprobe,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        (
            "stream=width,height,avg_frame_rate,r_frame_rate"
            ":stream_tags=rotate:stream_side_data=rotation:format=duration"
        ),
        "-of",
        "json",
        str(input_path),
    ]
    raw = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL)
    info = json.loads(raw)
    streams = info.get("streams") or []
    if not streams:
        raise RuntimeError(f"No video stream found: {input_path}")

    st = streams[0]
    width = int(st["width"])
    height = int(st["height"])

    rotation = 0
    tags = st.get("tags") or {}
    if "rotate" in tags:
        try:
            rotation = int(round(float(tags["rotate"])))
        except ValueError:
            rotation = 0
    for sd in st.get("side_data_list") or []:
        if "rotation" in sd:
            try:
                rotation = int(round(float(sd["rotation"])))
                break
            except ValueError:
                pass

    if abs(rotation) % 180 == 90:
        width, height = height, width

    width = (width // 2) * 2
    height = (height // 2) * 2
    if width <= 0 or height <= 0:
        raise RuntimeError(f"Invalid video dimensions: {width}x{height}")

    fps = _parse_fps(st.get("avg_frame_rate"))
    if not (1.0 <= fps <= 120.0):
        fps = _parse_fps(st.get("r_frame_rate"))
    if not (1.0 <= fps <= 120.0):
        fps = 30.0

    fmt = info.get("format") or {}
    try:
        duration = float(fmt.get("duration") or 0.0)
    except ValueError:
        duration = 0.0
    total_frames = max(1, int(round(duration * fps))) if duration > 0 else 0

    return VideoInfo(
        width=width,
        height=height,
        fps=fps,
        duration=duration,
        total_frames=total_frames,
        rotation=rotation,
    )


def check_blur_metadata(input_path: str | Path) -> dict[str, object]:
    """Read format.tags.comment via ffprobe to check best-effort plate_blurred=1 marker."""
    ffprobe = config.resolve_binary("ffprobe")
    cmd = [
        ffprobe,
        "-v",
        "error",
        "-show_entries",
        "format_tags=comment",
        "-of",
        "json",
        str(input_path),
    ]
    raw = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL)
    info = json.loads(raw)
    comment = ((info.get("format") or {}).get("tags") or {}).get("comment", "") or ""
    parts = {}
    for item in comment.split(";"):
        if "=" in item:
            k, v = item.split("=", 1)
            parts[k.strip()] = v.strip()
    blurred = parts.get("plate_blurred") == "1"
    targets = [t.strip() for t in parts.get("targets", "").split(",") if t.strip()]
    return {"blurred": blurred, "targets": targets, "comment": comment}


def build_vf(fps: float) -> str:
    """Build unified video filter chain for constant-FPS, even-dimension decoding.

    FFmpeg autorotate is kept enabled (default) so rotated streams are uprighted
    before scale, matching probe_video's rotation-swapped dimensions.
    """
    return f"fps={fps:.6f},scale=trunc(iw/2)*2:trunc(ih/2)*2"


def start_reader_proc(input_path: str | Path, fps: float) -> subprocess.Popen[bytes]:
    """Start ffmpeg decoder outputting constant-FPS bgr24 raw frames."""
    ffmpeg = config.resolve_binary("ffmpeg")
    cmd = [
        ffmpeg,
        "-loglevel",
        "error",
        "-i",
        str(input_path),
        "-vf",
        build_vf(fps),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-",
    ]
    return subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=10 * 1024 * 1024,
    )


def start_writer_proc(
    output_path: str | Path,
    input_path: str | Path,
    width: int,
    height: int,
    fps: float,
    targets: list[str] | None = None,
    hits: int = 0,
    total: int = 0,
) -> subprocess.Popen[bytes]:
    """Start ffmpeg encoder (no -shortest, AAC audio transcode, faststart, metadata)."""
    out_dir = os.path.dirname(os.path.abspath(str(output_path)))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    ffmpeg = config.resolve_binary("ffmpeg")
    target_str = ",".join(targets or ["plate"])
    comment = f"plate_blurred=1;targets={target_str};hits={hits};total={total}"

    cmd = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        f"{fps:.6f}",
        "-i",
        "-",
        "-i",
        str(input_path),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0?",
        "-c:v",
        config.VIDEO_CODEC,
        "-preset",
        config.VIDEO_PRESET,
        "-crf",
        str(config.VIDEO_CRF),
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        config.AUDIO_CODEC,
        "-b:a",
        config.AUDIO_BITRATE,
        "-movflags",
        "+faststart",
        "-metadata",
        f"comment={comment}",
        str(output_path),
    ]
    return subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=10 * 1024 * 1024,
    )


def drain_stream(pipe: object, chunks: list[bytes]) -> None:
    """Drain a subprocess pipe in a background thread to prevent deadlock."""
    if pipe is None:
        return
    try:
        while True:
            data = pipe.read(65536)  # type: ignore[attr-defined]
            if not data:
                break
            chunks.append(data)
    except Exception:
        pass
    finally:
        try:
            pipe.close()  # type: ignore[attr-defined]
        except Exception:
            pass


def close_proc_safely(
    proc: subprocess.Popen[bytes] | None,
    stderr_chunks: list[bytes] | None = None,
    threads: list[threading.Thread] | None = None,
) -> tuple[int, str]:
    """Flush/close stdin, join drain threads, wait for process exit, and return (rc, stderr)."""
    if proc is None:
        return 0, ""

    if proc.stdin is not None and not proc.stdin.closed:
        try:
            proc.stdin.flush()
        except (BrokenPipeError, ValueError, OSError):
            pass
        try:
            proc.stdin.close()
        except (BrokenPipeError, ValueError, OSError):
            pass

    if threads:
        for t in threads:
            t.join(timeout=10.0)

    rc = proc.wait()
    stderr_text = ""
    if stderr_chunks is not None:
        stderr_text = b"".join(stderr_chunks).decode("utf-8", errors="replace").strip()
    elif proc.stderr is not None and not proc.stderr.closed:
        try:
            stderr_text = proc.stderr.read().decode("utf-8", errors="replace").strip()
        except Exception:
            pass

    return rc, stderr_text


def extract_frame_jpeg(
    input_path: str | Path,
    frame_idx: int,
    fps: float,
    quality: int = 2,
) -> bytes:
    """Extract exact frame `frame_idx` as JPEG bytes aligned with start_reader_proc."""
    if frame_idx < 0:
        raise ValueError(f"frame_idx must be >= 0, got {frame_idx}")
    ffmpeg = config.resolve_binary("ffmpeg")
    vf = f"{build_vf(fps)},select='eq(n,{frame_idx})'"
    cmd = [
        ffmpeg,
        "-loglevel",
        "error",
        "-i",
        str(input_path),
        "-vf",
        vf,
        "-vsync",
        "vfr",
        "-vframes",
        "1",
        "-q:v",
        str(quality),
        "-f",
        "image2pipe",
        "-vcodec",
        "mjpeg",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0 or not proc.stdout:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"Failed to extract frame {frame_idx}: {err}")
    return proc.stdout
