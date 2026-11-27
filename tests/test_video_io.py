"""Unit and integration tests for core.video_io."""

from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np

import config
from core.video_io import (
    build_vf,
    check_blur_metadata,
    close_proc_safely,
    extract_frame_jpeg,
    probe_video,
    start_reader_proc,
    start_writer_proc,
)


def _make_rotated_sample(out_path: Path) -> None:
    """Create a 320x240 video with 90-deg Display Matrix rotation (displays as 240x320)."""
    ffmpeg = config.resolve_binary("ffmpeg")
    raw_path = out_path.with_suffix(".raw.mp4")
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=0.5:size=320x240:rate=10",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(raw_path),
        ],
        check=True,
    )
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-display_rotation:v:0",
            "90",
            "-i",
            str(raw_path),
            "-c",
            "copy",
            str(out_path),
        ],
        check=True,
    )
    raw_path.unlink(missing_ok=True)


def test_build_vf_format() -> None:
    assert build_vf(30.0) == "fps=30.000000,scale=trunc(iw/2)*2:trunc(ih/2)*2"


def test_probe_rotated_video_and_frame_alignment(tmp_path: Path) -> None:
    sample = tmp_path / "rotated.mp4"
    _make_rotated_sample(sample)

    info = probe_video(sample)
    assert abs(info.rotation) % 180 == 90
    assert info.width == 240
    assert info.height == 320
    assert info.fps == 10.0

    # Read frame 2 via reader pipe
    proc = start_reader_proc(sample, info.fps)
    frame_bytes = info.width * info.height * 3
    frames = []
    try:
        while True:
            raw = proc.stdout.read(frame_bytes) if proc.stdout else b""
            if not raw or len(raw) < frame_bytes:
                break
            frames.append(
                np.frombuffer(raw, dtype=np.uint8).reshape((info.height, info.width, 3)).copy()
            )
    finally:
        rc, err = close_proc_safely(proc)
    assert rc == 0, err
    assert len(frames) >= 3

    # Extract frame 2 as JPEG and verify dimensions & close pixel match (after JPEG compression)
    jpeg = extract_frame_jpeg(sample, frame_idx=2, fps=info.fps)
    decoded = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None
    assert decoded.shape == frames[2].shape
    mae = float(np.mean(np.abs(decoded.astype(np.float32) - frames[2].astype(np.float32))))
    assert mae < 5.0


def test_writer_metadata_and_check_blur_metadata(tmp_path: Path) -> None:
    sample = tmp_path / "in.mp4"
    _make_rotated_sample(sample)
    info = probe_video(sample)

    out = tmp_path / "out.mp4"
    writer = start_writer_proc(
        out, sample, info.width, info.height, info.fps, targets=["plate"], hits=3, total=5
    )
    blank = np.zeros((info.height, info.width, 3), dtype=np.uint8)
    for _ in range(5):
        assert writer.stdin is not None
        writer.stdin.write(blank.tobytes())
    rc, err = close_proc_safely(writer)
    assert rc == 0, err

    meta = check_blur_metadata(out)
    assert meta["blurred"] is True
    assert meta["targets"] == ["plate"]
    assert "plate_blurred=1" in str(meta["comment"])
