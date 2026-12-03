"""Pass 1 CLI: decode video, run detectors + quality filter + tracker, write tracks.json."""

from __future__ import annotations

import argparse
import json
import threading
from pathlib import Path
from typing import Any

import numpy as np

import config
from core.cmc import CameraMotionEstimator
from core.detectors.base import BaseDetector
from core.detectors.face_detector import FaceDetector
from core.detectors.plate_detector import PlateDetector
from core.detectors.sign_detector import SignDetector
from core.power import prevent_sleep
from core.quality_filter import filter_detections
from core.tracker import MultiTargetTracker
from core.tracks_io import load_tracks, merge_auto_tracks, save_tracks_atomic
from core.video_io import close_proc_safely, drain_stream, probe_video, start_reader_proc


def _build_detectors(
    targets: list[str],
    high_precision: bool,
    full_frame: bool,
    flip_tta: bool,
) -> list[BaseDetector]:
    detectors: list[BaseDetector] = []
    for t in targets:
        if t == "plate":
            detectors.append(
                PlateDetector(
                    high_precision=high_precision,
                    full_frame=full_frame,
                    flip_tta=flip_tta,
                )
            )
        elif t == "face":
            detectors.append(FaceDetector())
        elif t == "sign":
            detectors.append(SignDetector())
        else:
            raise ValueError(f"Unsupported target: {t!r}")
    return detectors


def run_pass1(
    input_path: Path,
    tracks_path: Path,
    targets: list[str],
    high_precision: bool = config.HIGH_PRECISION_MODE,
    full_frame: bool = config.ENABLE_FULL_FRAME,
    flip_tta: bool = config.ENABLE_FLIP_TTA,
) -> dict[str, Any]:
    """Run Pass 1 detection & tracking and atomically save tracks.json."""
    info = probe_video(input_path)
    detectors = _build_detectors(
        targets,
        high_precision=high_precision,
        full_frame=full_frame,
        flip_tta=flip_tta,
    )
    tracker = MultiTargetTracker(width=info.width, height=info.height)
    cmc = CameraMotionEstimator(scale=config.CMC_SCALE) if config.ENABLE_CMC else None

    reader = start_reader_proc(input_path, info.fps)
    stderr_chunks: list[bytes] = []
    t_err = threading.Thread(target=drain_stream, args=(reader.stderr, stderr_chunks), daemon=True)
    t_err.start()

    frame_bytes = info.width * info.height * 3
    frame_idx = 0
    raw_detections_by_frame: dict[str, list[dict[str, Any]]] = {}
    try:
        while True:
            raw = reader.stdout.read(frame_bytes) if reader.stdout else b""
            if not raw or len(raw) < frame_bytes:
                break
            frame = np.frombuffer(raw, dtype=np.uint8).reshape((info.height, info.width, 3)).copy()
            context: dict[str, Any] = {}
            all_dets = []
            for det in detectors:
                all_dets.extend(det.detect(frame, context))
            raw_plates = context.get("raw_plates") or []
            if raw_plates:
                raw_detections_by_frame[str(frame_idx)] = [
                    {
                        "box": [
                            round(rp["box"][0] / info.width, 5),
                            round(rp["box"][1] / info.height, 5),
                            round(rp["box"][2] / info.width, 5),
                            round(rp["box"][3] / info.height, 5),
                        ],
                        "conf": rp["conf"],
                        "source": rp["source"],
                    }
                    for rp in raw_plates
                ]
            filtered = filter_detections(frame, all_dets)
            affine = cmc.estimate(frame, exclude_boxes=context.get("vehicles")) if cmc else None
            tracker.update(
                frame_idx,
                filtered,
                vehicles=context.get("vehicles"),
                cmc_affine=affine,
            )
            frame_idx += 1
            if frame_idx % 5 == 0 or frame_idx == info.total_frames:
                total_hint = max(frame_idx, info.total_frames)
                print(f"PROGRESS {frame_idx}/{total_hint}", flush=True)
    finally:
        if reader.stdout and not reader.stdout.closed:
            try:
                reader.stdout.close()
            except Exception:
                pass
        rc, err = close_proc_safely(reader, stderr_chunks=stderr_chunks, threads=[t_err])

    if rc != 0 and frame_idx == 0:
        raise RuntimeError(f"FFmpeg decode failed (rc={rc}): {err}")

    tracks_out, needs_review, review_reasons = tracker.finalize(total_frames=frame_idx)
    vehicle_tracks = tracker.get_vehicle_tracks(total_frames=frame_idx)
    new_payload = {
        "version": 2,
        "video_file": input_path.name,
        "width": info.width,
        "height": info.height,
        "fps": info.fps,
        "total_frames": frame_idx,
        "enabled_targets": targets,
        "needs_review": needs_review,
        "review_reasons": review_reasons,
        "tracks": tracks_out,
        "vehicle_tracks": vehicle_tracks,
    }
    existing = load_tracks(tracks_path) if tracks_path.exists() else None
    merged = merge_auto_tracks(existing, new_payload)
    save_tracks_atomic(tracks_path, merged)

    raw_path = tracks_path.with_name(
        tracks_path.name.replace(".tracks.json", ".raw_detections.json")
        if tracks_path.name.endswith(".tracks.json")
        else f"{tracks_path.stem}.raw_detections.json"
    )
    raw_path.write_text(
        json.dumps(
            {
                "video_file": input_path.name,
                "width": info.width,
                "height": info.height,
                "frames": raw_detections_by_frame,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return merged


def main() -> int:
    parser = argparse.ArgumentParser(description="Pass 1: detect & track targets -> tracks.json")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--tracks", required=True, type=Path)
    parser.add_argument("--targets", default="plate", help="Comma-separated targets")
    parser.add_argument("--no-high-precision", action="store_true")
    parser.add_argument(
        "--full-frame",
        action="store_true",
        help="Also run full-frame plate detection alongside vehicle crops",
    )
    parser.add_argument(
        "--flip-tta",
        action="store_true",
        help="Enable horizontal-flip TTA on full frame",
    )
    parser.add_argument("--no-flip-tta", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    high_prec = not args.no_high_precision
    full_frame = args.full_frame or config.ENABLE_FULL_FRAME or (not high_prec)
    flip_tta = (args.flip_tta or config.ENABLE_FLIP_TTA) and (not args.no_flip_tta)

    targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    with prevent_sleep():
        result = run_pass1(
            input_path=args.input,
            tracks_path=args.tracks,
            targets=targets,
            high_precision=high_prec,
            full_frame=full_frame,
            flip_tta=flip_tta,
        )
    summary = {
        "status": "ok",
        "total_frames": result["total_frames"],
        "tracks": len(result["tracks"]),
        "needs_review": result["needs_review"],
    }
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
