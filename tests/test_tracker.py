"""Unit tests for core.quality_filter and core.tracker."""

from __future__ import annotations

import numpy as np

from core.detectors.base import Detection
from core.quality_filter import filter_detections
from core.tracker import MultiTargetTracker, interpolate_box_at_frame


def test_quality_filter_rejects_tiny_and_blurry() -> None:
    frame = np.zeros((200, 400, 3), dtype=np.uint8)
    # Sharp checkerboard in [50:90, 50:150]
    for y in range(50, 90, 2):
        for x in range(50, 150, 2):
            frame[y, x] = (255, 255, 255)

    dets = [
        Detection("plate", [10.0, 10.0, 30.0, 20.0], 0.9),  # too small (20x10)
        Detection("plate", [200.0, 50.0, 260.0, 80.0], 0.9),  # flat black -> blurry
        Detection("plate", [50.0, 50.0, 150.0, 90.0], 0.9),  # sharp & large enough
    ]
    kept = filter_detections(frame, dets)
    assert len(kept) == 1
    assert kept[0].box == [50.0, 50.0, 150.0, 90.0]


def test_tracker_interpolates_gap_and_normalizes() -> None:
    tracker = MultiTargetTracker(width=1000, height=1000)
    # Moving plate with a 4-frame gap (frames 0,1,2, then 7,8,9)
    for f in [0, 1, 2, 7, 8, 9]:
        x = 100.0 + f * 10.0
        tracker.update(f, [Detection("plate", [x, 200.0, x + 80.0, 230.0], 0.85)])

    tracks, needs_review, _ = tracker.finalize(total_frames=20)
    assert len(tracks) == 1
    assert needs_review is False
    kfs = tracks[0]["keyframes"]
    # Extrapolated tail should reach beyond frame 9, and all coords in [0, 1]
    assert kfs[0]["frame"] == 0
    assert kfs[-1]["frame"] > 9
    for kf in kfs:
        assert all(0.0 <= v <= 1.0 for v in kf["box"])

    # Interpolated box at gap frame 4 should be near x=140 -> 0.14
    box4 = interpolate_box_at_frame(kfs, 4)
    assert box4 is not None
    assert abs(box4[0] - 0.14) < 0.015


def test_tracker_drops_short_low_conf_and_flags_vehicle_without_plate() -> None:
    tracker = MultiTargetTracker(width=1000, height=1000)
    # 1-frame low-conf noise -> should be dropped
    tracker.update(0, [Detection("plate", [10.0, 10.0, 60.0, 30.0], 0.18)])
    # Large vehicle persisting 20 frames with no plate -> needs_review=True
    for f in range(20):
        tracker.update(f, [], vehicles=[[200.0, 200.0, 600.0, 600.0]])

    tracks, needs_review, reasons = tracker.finalize(total_frames=20)
    assert tracks == []
    assert needs_review is True
    assert len(reasons) >= 1
