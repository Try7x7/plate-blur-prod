"""tracks.json v2 data protocol: atomic I/O, v1->v2 migration, and manual edit preservation."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 2
DEFAULT_PAD_X = 0.20
DEFAULT_PAD_Y = 0.28


def _clamp_box(box: list[float]) -> list[float]:
    return [round(max(0.0, min(1.0, float(v))), 6) for v in box[:4]]


def _normalize_track(track: dict[str, Any], default_id: int) -> dict[str, Any]:
    keyframes = []
    for kf in track.get("keyframes", []):
        keyframes.append(
            {
                "frame": int(kf["frame"]),
                "box": _clamp_box(kf["box"]),
            }
        )
    keyframes.sort(key=lambda k: k["frame"])
    return {
        "id": int(track.get("id", default_id)),
        "category": str(track.get("category", "plate")),
        "source": str(track.get("source", "auto")),
        "enabled": bool(track.get("enabled", True)),
        "blur_style": str(track.get("blur_style", "gaussian")),
        "pad_x": float(track.get("pad_x", DEFAULT_PAD_X)),
        "pad_y": float(track.get("pad_y", DEFAULT_PAD_Y)),
        "keyframes": keyframes,
    }


def migrate_to_v2(data: dict[str, Any]) -> dict[str, Any]:
    """Migrate a tracks.json payload (v1 or partial v2) to strict v2 schema."""
    version = int(data.get("version", 1))
    width = int(data.get("width", 0))
    height = int(data.get("height", 0))
    raw_tracks = data.get("tracks", [])

    tracks: list[dict[str, Any]] = []
    for idx, tr in enumerate(raw_tracks, start=1):
        norm = _normalize_track(tr, default_id=idx)
        # v1 could store pixel coordinates if width/height > 0 and values > 1.0
        if version < 2 and width > 0 and height > 0:
            for kf in tr.get("keyframes", []):
                box = kf["box"]
                if any(float(v) > 1.0 for v in box):
                    norm_box = [
                        float(box[0]) / width,
                        float(box[1]) / height,
                        float(box[2]) / width,
                        float(box[3]) / height,
                    ]
                    kf_idx = tr["keyframes"].index(kf)
                    norm["keyframes"][kf_idx]["box"] = _clamp_box(norm_box)
        tracks.append(norm)

    raw_vehicles = data.get("vehicle_tracks", [])
    vehicle_tracks = [
        _normalize_track(vt, default_id=idx) for idx, vt in enumerate(raw_vehicles, start=1)
    ]

    return {
        "version": SCHEMA_VERSION,
        "video_file": str(data.get("video_file", "")),
        "width": width,
        "height": height,
        "fps": float(data.get("fps", 30.0)),
        "total_frames": int(data.get("total_frames", 0)),
        "enabled_targets": list(data.get("enabled_targets", ["plate"])),
        "needs_review": bool(data.get("needs_review", False)),
        "review_reasons": list(data.get("review_reasons", [])),
        "tracks": tracks,
        "vehicle_tracks": vehicle_tracks,
    }


def load_tracks(path: Path) -> dict[str, Any]:
    """Load tracks.json and migrate to v2 if needed."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return migrate_to_v2(raw)


def save_tracks_atomic(path: Path, data: dict[str, Any]) -> None:
    """Atomically write tracks.json via a same-directory temp file + os.replace."""
    payload = migrate_to_v2(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(str(tmp_path), str(path))
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def merge_auto_tracks(existing: dict[str, Any] | None, new_data: dict[str, Any]) -> dict[str, Any]:
    """Merge new Pass 1 auto tracks while preserving all manual (source != 'auto') tracks."""
    merged = migrate_to_v2(new_data)
    if not existing:
        return merged

    existing_v2 = migrate_to_v2(existing)
    manual_tracks = [tr for tr in existing_v2["tracks"] if tr.get("source", "auto") != "auto"]
    if not manual_tracks:
        return merged

    used_ids = {tr["id"] for tr in manual_tracks}
    next_id = max(used_ids, default=0) + 1
    auto_tracks = []
    for tr in merged["tracks"]:
        tr_copy = dict(tr)
        if tr_copy["id"] in used_ids:
            tr_copy["id"] = next_id
            next_id += 1
        used_ids.add(tr_copy["id"])
        auto_tracks.append(tr_copy)

    merged["tracks"] = auto_tracks + manual_tracks
    return merged
