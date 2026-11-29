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
    # Sudden +160px jump on frame 5 (> 3x box width; would pollute vx=+96px without CMC state prop)
    # plus an occlusion on frame 6 during another +40px camera pan
    pos = 200.0
    for f in range(12):
        step_dx = 160.0 if f == 5 else (40.0 if f == 6 else 0.0)
        pos += step_dx
        affine = np.array([[1.0, 0.0, step_dx], [0.0, 1.0, 0.0]], dtype=np.float32)
        dets = [] if f == 6 else [Detection("plate", [pos, 400.0, pos + 50.0, 420.0], 0.85)]
        tracker.update(f, dets, cmc_affine=affine)
    tracks, _, _ = tracker.finalize(total_frames=12)
    assert len(tracks) == 1


def test_warp_box_does_not_inflate_aabb_under_camera_roll() -> None:
    theta = np.deg2rad(15.0)
    c, s = float(np.cos(theta)), float(np.sin(theta))
    rot = np.array([[c, -s, 0.0], [s, c, 0.0]], dtype=np.float32)
    b = [100.0, 200.0, 160.0, 220.0]  # 60x20
    for _ in range(10):
        b = warp_box(b, rot)
    assert abs((b[2] - b[0]) - 60.0) < 1e-4
    assert abs((b[3] - b[1]) - 20.0) < 1e-4


def test_zero_iou_two_plates_disambiguated_by_hybrid_distance_cost() -> None:
    tracker = MultiTargetTracker(width=1000, height=1000)
    # Two thin plates (width 30, height 8) jumping +12px in y per frame -> IoU == 0 every frame!
    for f in range(8):
        y_top = 100.0 + f * 12.0
        y_bot = 500.0 + f * 12.0
        dets = [
            Detection("plate", [200.0, y_bot, 230.0, y_bot + 8.0], 0.85),
            Detection("plate", [200.0, y_top, 230.0, y_top + 8.0], 0.85),
        ]
        tracker.update(f, dets)
    tracks, _, _ = tracker.finalize(total_frames=8)
    assert len(tracks) == 2


def test_time_aware_hampel_preserves_post_gap_shift() -> None:
    # Segment 1 (0..4) at rx=0.30..0.60, 40-frame gap, Segment 2 (45..47) shifted to 0.42..0.72
    rel_obs = {f: [0.30, 0.60, 0.60, 0.72] for f in range(5)}
    for f in (45, 46, 47):
        rel_obs[f] = [0.42, 0.60, 0.72, 0.72]
    cleaned = reject_relative_outliers(rel_obs)
    assert all(f in cleaned for f in (45, 46, 47))


def test_rdp_simplification_bounds_error_and_respects_max_gap() -> None:
    from core.tracker import simplify_to_keyframes

    # Curved 40-frame trajectory
    dense = {}
    for f in range(40):
        x = 100.0 + 5.0 * f + 25.0 * np.sin(f / 6.0)
        y = 300.0 + 18.0 * np.cos(f / 5.0)
        dense[f] = [x, y, x + 50.0, y + 16.0]
    kfs = simplify_to_keyframes(dense, width=1000, height=1000, turn_tol_px=1.5)
    assert len(kfs) < 25  # Compressed relative to 40 dense frames
    for f in range(40):
        interp = interpolate_box_at_frame(kfs, f)
        assert interp is not None
        err_px = max(abs(interp[j] * 1000.0 - dense[f][j]) for j in range(4))
        assert err_px <= 1.55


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


def test_perspective_rcy_shift_with_tight_crop_never_pulls_plate_upward() -> None:
    """Regression test for IMG_0624 #3 at 16s: tight crop rh must never yank rcy to distant ref."""
    tracker = MultiTargetTracker(width=1000, height=1000)
    # Distant 0..39: small car (vh=80), loose plate h=12 (rh=0.15), high in box (rcy=0.25)
    for f in range(40):
        vbox = [400.0, 500.0, 500.0, 580.0]
        pbox = [435.0, 514.0, 465.0, 526.0]  # cy=520 -> rcy=0.25, rh=0.15
        tracker.update(f, [Detection("plate", pbox, 0.80)], vehicles=[vbox])
    # Close-up 40..59: larger car (vh=160), tight crop h=14 (rh=0.0875), true cy=608 (rcy=0.425)
    for f in range(40, 60):
        vbox = [400.0, 540.0, 600.0, 700.0]
        pbox = [470.0, 601.0, 530.0, 615.0]  # cy=608 -> rcy=0.425, rw=0.30, rh=0.0875
        tracker.update(f, [Detection("plate", pbox, 0.85)], vehicles=[vbox])

    tracks, _, _ = tracker.finalize(total_frames=60)
    assert len(tracks) == 1
    box50 = interpolate_box_at_frame(tracks[0]["keyframes"], 50)
    assert box50 is not None
    cy50 = (box50[1] + box50[3]) * 0.5 * 1000.0
    # Must stay dead-on true plate center 608px (within 3px), NOT yanked upward toward 580px!
    assert abs(cy50 - 608.0) <= 3.0
