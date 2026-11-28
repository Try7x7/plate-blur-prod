"""Tests for Camera Motion Compensation (core.cmc) and outlier rejection (core.smoothing)."""

from __future__ import annotations

import cv2
import numpy as np

from core.cmc import CameraMotionEstimator, warp_box
from core.detectors.base import Detection
from core.smoothing import reject_relative_outliers
from core.tracker import MultiTargetTracker, interpolate_box_at_frame


def test_cmc_estimates_camera_translation_ignoring_moving_foreground() -> None:
    rng = np.random.default_rng(7)
    # Textured background image (400x400)
    bg = rng.integers(0, 255, size=(400, 400, 3), dtype=np.uint8)
    # Draw sharp corners/squares on background
    for y in range(20, 380, 40):
        for x in range(20, 380, 40):
            cv2.rectangle(bg, (x, y), (x + 12, y + 12), (255, 255, 255), -1)

    # Shift entire scene by (+20, -12) px to simulate camera shake
    shift_m = np.array([[1.0, 0.0, 20.0], [0.0, 1.0, -12.0]], dtype=np.float32)
    f1 = bg.copy()
    f2 = cv2.warpAffine(bg, shift_m, (400, 400))

    cmc = CameraMotionEstimator(scale=0.5)
    m0 = cmc.estimate(f1)
    assert np.allclose(m0, np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32))

    m1 = cmc.estimate(f2, exclude_boxes=[[150.0, 150.0, 250.0, 250.0]])
    assert abs(float(m1[0, 2]) - 20.0) < 2.0
    assert abs(float(m1[1, 2]) - (-12.0)) < 2.0

    warped = warp_box([100.0, 100.0, 140.0, 120.0], m1)
    assert abs(warped[0] - 120.0) < 2.0
    assert abs(warped[1] - 88.0) < 2.0


def test_tracker_maintains_id_across_sudden_camera_shake_with_cmc() -> None:
    tracker = MultiTargetTracker(width=1000, height=1000)
    # Sudden +80px jump on frame 5 (larger than box width 50px) compensated by cmc_affine
    for f in range(10):
        dx = 80.0 if f >= 5 else 0.0
        affine = (
            np.array([[1.0, 0.0, 80.0], [0.0, 1.0, 0.0]], dtype=np.float32)
            if f == 5
            else np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
        )
        tracker.update(
            f,
            [Detection("plate", [200.0 + dx, 400.0, 250.0 + dx, 420.0], 0.85)],
            cmc_affine=affine,
        )
    tracks, _, _ = tracker.finalize(total_frames=10)
    assert len(tracks) == 1


def test_reject_relative_outliers_drops_single_frame_glitch() -> None:
    rel_obs = {f: [0.30, 0.60, 0.60, 0.72] for f in range(10)}
    # Inject a sudden 1-frame detector glitch on frame 5 (jumps to bumper/roof)
    rel_obs[5] = [0.70, 0.20, 0.90, 0.35]
    cleaned = reject_relative_outliers(rel_obs)
    assert 5 not in cleaned
    assert len(cleaned) == 9


def test_horizontal_exit_preserves_plate_height() -> None:
    tracker = MultiTargetTracker(width=1000, height=1000)
    for f in range(20):
        vx1 = 760.0 + f * 12.0
        vx2 = min(1000.0, vx1 + 180.0)
        vbox = [vx1, 400.0, vx2, 560.0]
        # Inside frame: plate height=24px; once vehicle hits right edge, raw height shrinks to 10px
        if vx2 < 996.0:
            pbox = [vx1 + 50.0, 490.0, vx1 + 110.0, 514.0]
        else:
            pbox = [min(970.0, vx1 + 50.0), 497.0, min(999.0, vx1 + 85.0), 507.0]
        tracker.update(f, [Detection("plate", pbox, 0.85)], vehicles=[vbox])

    tracks, _, _ = tracker.finalize(total_frames=20)
    assert len(tracks) == 1
    last_box = interpolate_box_at_frame(tracks[0]["keyframes"], tracks[0]["keyframes"][-1]["frame"])
    assert last_box is not None
    # Height on exit should stay close to pre-exit 24px (>= 20px), not collapse to 10px
    assert (last_box[3] - last_box[1]) * 1000.0 >= 20.0
