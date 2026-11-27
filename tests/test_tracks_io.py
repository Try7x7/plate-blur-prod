"""Tests for tracks.json v2 protocol."""

from pathlib import Path

from core.tracks_io import (
    SCHEMA_VERSION,
    load_tracks,
    merge_auto_tracks,
    migrate_to_v2,
    save_tracks_atomic,
)


def test_atomic_write_and_load(tmp_path: Path) -> None:
    target = tmp_path / "tracks.json"
    data = {
        "version": 2,
        "video_file": "sample.mp4",
        "width": 1080,
        "height": 1920,
        "fps": 30.0,
        "total_frames": 63,
        "enabled_targets": ["plate"],
        "needs_review": False,
        "review_reasons": [],
        "tracks": [
            {
                "id": 1,
                "category": "plate",
                "source": "auto",
                "enabled": True,
                "blur_style": "gaussian",
                "pad_x": 0.20,
                "pad_y": 0.28,
                "keyframes": [
                    {"frame": 10, "box": [0.1342, 0.4348, 0.2685, 0.4609]},
                    {"frame": 0, "box": [0.1111, 0.4375, 0.2407, 0.4635]},
                ],
            }
        ],
    }
    save_tracks_atomic(target, data)
    assert target.exists()
    # No leftover .tmp files
    assert list(tmp_path.glob("*.tmp")) == []

    loaded = load_tracks(target)
    assert loaded["version"] == SCHEMA_VERSION
    # Keyframes should be sorted by frame
    assert [k["frame"] for k in loaded["tracks"][0]["keyframes"]] == [0, 10]


def test_v1_to_v2_migration_normalizes_pixel_boxes() -> None:
    v1 = {
        "video_file": "legacy.mp4",
        "width": 1000,
        "height": 2000,
        "tracks": [
            {
                "id": 1,
                "keyframes": [{"frame": 0, "box": [100, 200, 300, 400]}],
            }
        ],
    }
    v2 = migrate_to_v2(v1)
    assert v2["version"] == 2
    assert v2["enabled_targets"] == ["plate"]
    assert v2["tracks"][0]["source"] == "auto"
    assert v2["tracks"][0]["keyframes"][0]["box"] == [0.1, 0.1, 0.3, 0.2]


def test_merge_preserves_manual_tracks_without_id_collision() -> None:
    existing = {
        "version": 2,
        "video_file": "sample.mp4",
        "width": 1080,
        "height": 1920,
        "tracks": [
            {
                "id": 1,
                "category": "plate",
                "source": "auto",
                "keyframes": [{"frame": 0, "box": [0.1, 0.1, 0.2, 0.2]}],
            },
            {
                "id": 2,
                "category": "plate",
                "source": "manual",
                "keyframes": [{"frame": 5, "box": [0.3, 0.3, 0.4, 0.4]}],
            },
        ],
    }
    new_pass1 = {
        "version": 2,
        "video_file": "sample.mp4",
        "width": 1080,
        "height": 1920,
        "tracks": [
            {
                "id": 2,
                "category": "plate",
                "source": "auto",
                "keyframes": [{"frame": 0, "box": [0.15, 0.15, 0.25, 0.25]}],
            }
        ],
    }
    merged = merge_auto_tracks(existing, new_pass1)
    sources = [t["source"] for t in merged["tracks"]]
    ids = [t["id"] for t in merged["tracks"]]
    assert "manual" in sources
    assert "auto" in sources
    assert len(ids) == len(set(ids)) == 2
