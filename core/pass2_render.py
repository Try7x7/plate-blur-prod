"""Pass 2 CLI: render blurred video from tracks.json without loading ONNX."""

from __future__ import annotations

import argparse
import json
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from core.power import prevent_sleep
from core.tracker import interpolate_box_at_frame
from core.tracks_io import load_tracks
from core.video_io import (
    close_proc_safely,
    drain_stream,
    probe_video,
    start_reader_proc,
    start_writer_proc,
)


def _expand_norm_box(
    norm_box: list[float],
    width: int,
    height: int,
    pad_x: float,
    pad_y: float,
) -> tuple[int, int, int, int]:
    x1 = norm_box[0] * width
    y1 = norm_box[1] * height
    x2 = norm_box[2] * width
    y2 = norm_box[3] * height
    w = max(1.0, x2 - x1)
    h = max(1.0, y2 - y1)
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5
    new_w = w * (1.0 + pad_x)
    new_h = h * (1.0 + pad_y)
    bx1 = max(0, min(width - 1, int(round(cx - new_w * 0.5))))
    by1 = max(0, min(height - 1, int(round(cy - new_h * 0.5))))
    bx2 = max(bx1 + 1, min(width, int(round(cx + new_w * 0.5))))
    by2 = max(by1 + 1, min(height, int(round(cy + new_h * 0.5))))
    return bx1, by1, bx2, by2


def _blur_boxes(
    frame: np.ndarray,
    boxes: list[tuple[int, int, int, int, str]],
    draw_boxes: bool = False,
) -> np.ndarray:
    out = frame.copy()
    for x1, y1, x2, y2, style in boxes:
        if x2 <= x1 or y2 <= y1:
            continue
        roi = out[y1:y2, x1:x2]
        if roi.size == 0:
            continue
        if style == "pixelate":
            rh, rw = roi.shape[:2]
            small = cv2.resize(
                roi, (max(1, rw // 12), max(1, rh // 12)), interpolation=cv2.INTER_LINEAR
            )
            out[y1:y2, x1:x2] = cv2.resize(small, (rw, rh), interpolation=cv2.INTER_NEAREST)
        else:
            k = int(max(x2 - x1, y2 - y1) * 0.45) | 1
            k = max(15, min(51, k))
            out[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (k, k), 0)
        if draw_boxes:
            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
    return out


def run_pass2(
    input_path: Path,
    tracks_path: Path,
    output_path: Path,
    draw_boxes: bool = False,
) -> dict[str, Any]:
    """Render blurred output video from tracks.json."""
    info = probe_video(input_path)
    data = load_tracks(tracks_path)
    active_tracks = [t for t in data["tracks"] if t.get("enabled", True)]

    total_hint = max(1, int(data.get("total_frames") or info.total_frames or 1))
    hits = sum(1 for t in active_tracks if t.get("keyframes"))
    targets = list(data.get("enabled_targets") or ["plate"])

    reader = start_reader_proc(input_path, info.fps)
    tmp_output = output_path.with_name(f".{output_path.stem}.rendering{output_path.suffix}")
    writer = start_writer_proc(
        output_path=tmp_output,
        input_path=input_path,
        width=info.width,
        height=info.height,
        fps=info.fps,
        targets=targets,
        hits=hits,
        total=total_hint,
    )

    r_err_chunks: list[bytes] = []
    w_err_chunks: list[bytes] = []
    t_r = threading.Thread(target=drain_stream, args=(reader.stderr, r_err_chunks), daemon=True)
    t_w = threading.Thread(target=drain_stream, args=(writer.stderr, w_err_chunks), daemon=True)
    t_r.start()
    t_w.start()

    frame_bytes = info.width * info.height * 3
    frame_idx = 0
    blurred_frames = 0
    try:
        while True:
            raw = reader.stdout.read(frame_bytes) if reader.stdout else b""
            if not raw or len(raw) < frame_bytes:
                break
            frame = np.frombuffer(raw, dtype=np.uint8).reshape((info.height, info.width, 3)).copy()
            frame_boxes: list[tuple[int, int, int, int, str]] = []
            for tr in active_tracks:
                if tr.get("source") == "auto":
                    norm_box = interpolate_box_at_frame(tr["keyframes"], frame_idx)
                else:
                    norm_box = interpolate_box_at_frame(tr["keyframes"], frame_idx, max_gap=None)
                if norm_box is None:
                    continue
                bx1, by1, bx2, by2 = _expand_norm_box(
                    norm_box,
                    info.width,
                    info.height,
                    pad_x=float(tr.get("pad_x", 0.20)),
                    pad_y=float(tr.get("pad_y", 0.28)),
                )
                frame_boxes.append((bx1, by1, bx2, by2, str(tr.get("blur_style", "gaussian"))))
            if frame_boxes:
                blurred_frames += 1
            out_frame = _blur_boxes(frame, frame_boxes, draw_boxes=draw_boxes)
            if writer.stdin is None or writer.stdin.closed:
                raise RuntimeError("FFmpeg writer stdin closed unexpectedly")
            writer.stdin.write(out_frame.tobytes())
            frame_idx += 1
            if frame_idx % 10 == 0 or frame_idx == total_hint:
                print(f"PROGRESS {frame_idx}/{max(frame_idx, total_hint)}", flush=True)
    finally:
        if reader.stdout and not reader.stdout.closed:
            try:
                reader.stdout.close()
            except Exception:
                pass
        w_rc, w_err = close_proc_safely(writer, stderr_chunks=w_err_chunks, threads=[t_w])
        r_rc, r_err = close_proc_safely(reader, stderr_chunks=r_err_chunks, threads=[t_r])

    if w_rc != 0:
        tmp_output.unlink(missing_ok=True)
        raise RuntimeError(f"FFmpeg encode failed (rc={w_rc}): {w_err}")
    if r_rc != 0 and frame_idx == 0:
        tmp_output.unlink(missing_ok=True)
        raise RuntimeError(f"FFmpeg decode failed (rc={r_rc}): {r_err}")

    tmp_output.replace(output_path)

    return {
        "status": "ok",
        "frames": frame_idx,
        "blurred_frames": blurred_frames,
        "active_tracks": len(active_tracks),
        "output": str(output_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Pass 2: render blurred MP4 from tracks.json")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--tracks", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--draw-boxes", action="store_true")
    args = parser.parse_args()

    with prevent_sleep():
        summary = run_pass2(
            input_path=args.input,
            tracks_path=args.tracks,
            output_path=args.output,
            draw_boxes=args.draw_boxes,
        )
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
