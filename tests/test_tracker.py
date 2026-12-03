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
        Detection("plate", [10.0, 10.0, 20.0, 14.0], 0.9),  # too small (10x4)
        Detection("plate", [50.0, 50.0, 80.0, 110.0], 0.9),  # vertical strip (W/H=0.5)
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


def test_vehicle_anchored_bridges_long_plate_gap_with_nonlinear_motion() -> None:
    tracker = MultiTargetTracker(width=1000, height=1000)
    # Vehicle moves nonlinearly (accelerating + curving) across 50 frames
    for f in range(50):
        vx = 100.0 + f * 4.0 + 0.1 * (f**2)
        vy = 300.0 + 30.0 * np.sin(f / 8.0)
        vbox = [vx, vy, vx + 200.0, vy + 150.0]
        # Plate is detected only on frames 5..9 and 40..44 (30-frame gap > TRACK_MAX_GAP=15!)
        dets = []
        if 5 <= f <= 9 or 40 <= f <= 44:
            pbox = [vx + 70.0, vy + 100.0, vx + 130.0, vy + 120.0]
            dets.append(Detection("plate", pbox, 0.8))
        tracker.update(f, dets, vehicles=[vbox])

    tracks, needs_review, _ = tracker.finalize(total_frames=50)
    # Two fragmented segments must merge into 1 continuous vehicle-anchored track
    assert len(tracks) == 1
    assert needs_review is False
    kfs = tracks[0]["keyframes"]
    # Head/tail extended along vehicle box
    assert kfs[0]["frame"] == 0
    assert kfs[-1]["frame"] == 49
    # Mid-gap frame 25 should follow the vehicle's sinusoidal vy closely!
    box25 = interpolate_box_at_frame(kfs, 25)
    assert box25 is not None
    expected_vx = 100.0 + 25 * 4.0 + 0.1 * (25**2)
    expected_vy = 300.0 + 30.0 * np.sin(25 / 8.0)
    assert abs(box25[0] * 1000.0 - (expected_vx + 70.0)) < 5.0
    assert abs(box25[1] * 1000.0 - (expected_vy + 100.0)) < 5.0


def test_dedupe_overlapping_duplicate_track() -> None:
    tracker = MultiTargetTracker(width=1000, height=1000)
    # Long track across 0..59 and overlapping shorter duplicate track across 15..45
    for f in range(60):
        dets = [Detection("plate", [400.0, 500.0, 460.0, 520.0], 0.85)]
        if 15 <= f <= 45:
            dets.append(Detection("plate", [410.0, 500.0, 470.0, 520.0], 0.50))
        tracker.update(f, dets)

    tracks, _, _ = tracker.finalize(total_frames=60)
    assert len(tracks) == 1
    assert tracks[0]["keyframes"][0]["frame"] == 0
    assert tracks[0]["keyframes"][-1]["frame"] == 59


def test_fuse_or_nms_merges_contained_half_plate_into_full_plate() -> None:
    from core.detectors.plate_detector import fuse_or_nms_boxes

    # Half-plate box has higher confidence (0.75) inside full-plate box (0.60)
    boxes = np.array(
        [
            [100.0, 200.0, 125.0, 218.0],  # half plate
            [100.0, 200.0, 155.0, 218.0],  # full plate
            [110.0, 198.0, 118.0, 210.0],  # tiny noisy sliver should NOT inflate full plate
        ],
        dtype=np.float32,
    )
    scores = np.array([0.75, 0.60, 0.50], dtype=np.float32)
    fused = fuse_or_nms_boxes(boxes, scores, iou_thres=0.45, containment_thres=0.70)
    assert len(fused) == 1
    box, score, _ = fused[0]
    assert score == 0.75
    assert box == [100.0, 200.0, 155.0, 218.0]


def test_canonical_relative_size_prevents_half_plate_collapse() -> None:
    tracker = MultiTargetTracker(width=1000, height=1000)
    for f in range(20):
        vbox = [200.0, 300.0, 400.0, 500.0]
        # First 10 frames: full plate (width 60px); last 10 frames: half-plate collapse (width 22px)
        if f < 10:
            pbox = [270.0, 420.0, 330.0, 440.0]
        else:
            pbox = [270.0, 420.0, 292.0, 438.0]
        tracker.update(f, [Detection("plate", pbox, 0.8)], vehicles=[vbox])

    tracks, _, _ = tracker.finalize(total_frames=20)
    assert len(tracks) == 1
    box15 = interpolate_box_at_frame(tracks[0]["keyframes"], 15)
    assert box15 is not None
    # Restored width should stay close to canonical 60px (>= 50px), not collapse to 22px
    assert (box15[2] - box15[0]) * 1000.0 >= 50.0


def test_edge_clipped_vehicle_stops_tail_extension() -> None:
    tracker = MultiTargetTracker(width=1000, height=1000)
    for f in range(25):
        # Vehicle moves right and gets clipped at right edge (x2=1000) starting at frame 15
        vx1 = 700.0 + f * 15.0
        vx2 = min(1000.0, vx1 + 180.0)
        vbox = [vx1, 400.0, vx2, 560.0]
        dets = []
        if 4 <= f <= 12:
            dets.append(Detection("plate", [vx1 + 60.0, 500.0, vx1 + 120.0, 520.0], 0.8))
        tracker.update(f, dets, vehicles=[vbox])

    tracks, _, _ = tracker.finalize(total_frames=25)
    assert len(tracks) == 1
    kfs = tracks[0]["keyframes"]
    # Plate reaches [940, 1000] at f=12 moving +15 px/f -> last visible at f=15 ([985, 1000]),
    # off-screen by f=16, so track must stop cleanly by f=15 (never dragging to f=24).
    assert 12 <= kfs[-1]["frame"] <= 15
    assert kfs[-1]["box"][2] == 1.0


def test_vehicle_tracks_deduplicated_for_overlapping_car_and_truck() -> None:
    tracker = MultiTargetTracker(width=1000, height=1000)
    for f in range(30):
        # Two overlapping vehicle detections (IoU ~0.95) on same car
        v1 = [200.0, 300.0, 400.0, 500.0]
        v2 = [202.0, 302.0, 398.0, 498.0]
        tracker.update(f, [], vehicles=[v1, v2] if 5 <= f <= 25 else [v1])

    tracker.finalize(total_frames=30)
    vtracks = tracker.get_vehicle_tracks(total_frames=30)
    assert len(vtracks) == 1


def test_adjacent_vehicles_never_domino_swap_ids() -> None:
    """Regression test for IMG_0624 #3: leftmost car dropout must never shift vehicle IDs right."""
    tracker = MultiTargetTracker(width=1080, height=1920)
    # Three side-by-side parked cars: left [180..320], Audi [340..530], van [550..750]
    for f in range(15):
        vehs = [[340.0, 920.0, 530.0, 1070.0], [550.0, 880.0, 750.0, 1040.0]]
        if f < 10:
            vehs.insert(0, [180.0, 900.0, 320.0, 1020.0])
        else:
            # New car appears on far right when leftmost car exits
            vehs.append([770.0, 890.0, 960.0, 1050.0])
        tracker.update(f, [Detection("plate", [405.0, 995.0, 465.0, 1010.0], 0.78)], vehicles=vehs)

    tracker.finalize(total_frames=15)
    vtracks = tracker.get_vehicle_tracks(total_frames=15)
    # Find vehicle track that started on the Audi [340..530]
    audi_vt = next(vt for vt in vtracks if abs(vt["keyframes"][0]["box"][0] * 1080.0 - 340.0) < 5.0)
    end_x1 = audi_vt["keyframes"][-1]["box"][0] * 1080.0
    # Must remain on Audi (~340), NOT jump +210px onto the van (~550)
    assert abs(end_x1 - 340.0) < 10.0


def test_pixel_continuous_plate_never_deleted_by_vehicle_jitter() -> None:
    """Regression test for IMG_0624 #3 at f=507 & f=525: smooth pixel plate survives vbox jump."""
    tracker = MultiTargetTracker(width=1000, height=1000)
    for f in range(25):
        cx = 500.0 + f * 5.0
        pbox = [cx - 30.0, 600.0, cx + 30.0, 615.0]
        # On frames 12..13, vehicle box suddenly shifts +60px right (partial occlusion glitch)
        shift = 60.0 if f in (12, 13) else 0.0
        vbox = [cx - 100.0 + shift, 520.0, cx + 100.0 + shift, 680.0]
        tracker.update(f, [Detection("plate", pbox, 0.76)], vehicles=[vbox])

    tracks, _, _ = tracker.finalize(total_frames=25)
    assert len(tracks) == 1
    box12 = interpolate_box_at_frame(tracks[0]["keyframes"], 12)
    assert box12 is not None
    cx12 = (box12[0] + box12[2]) * 0.5 * 1000.0
    # True plate center at f=12 is 560.0; must NOT jump toward 620.0!
    assert abs(cx12 - 560.0) <= 3.0


def test_unconfirmed_low_conf_noise_never_merges_with_real_plate() -> None:
    """Regression test for IMG_0624 #17: low-conf ground line on emerging car is dropped."""
    tracker = MultiTargetTracker(width=1080, height=1920)
    for f in range(80):
        # Emerging car grows from narrow rear-wheel sliver (w=50) to full car (w=180)
        vw = min(180.0, 50.0 + f * 2.5)
        vbox = [1060.0 - vw, 910.0, 1060.0, 1050.0]
        dets = []
        if 0 <= f <= 6:
            # Low-confidence (< TRACK_HIGH_CONF=0.38) ground parking line false positive
            dets.append(Detection("plate", [1020.0, 1015.0, 1040.0, 1025.0], 0.34))
        elif f >= 45:
            # Confirmed real plate once front bumper clears wall
            dets.append(Detection("plate", [950.0, 1010.0, 1005.0, 1025.0], 0.76))
        tracker.update(f, dets, vehicles=[vbox])

    tracks, _, _ = tracker.finalize(total_frames=80)
    assert len(tracks) == 1
    # Must NOT include the early unconfirmed ground-line frames 0..6
    assert tracks[0]["keyframes"][0]["frame"] >= 20


def test_merge_colinear_vehicle_fragments_unions_split_plate() -> None:
    """Regression test for IMG_0624 #17 at f=372: left & right fragments split by tree trunk."""
    from core.detectors.plate_detector import merge_colinear_vehicle_fragments

    vehicles = [[880.0, 910.0, 1060.0, 1050.0], [600.0, 910.0, 780.0, 1050.0]]
    fused = [
        ([1040.0, 998.0, 1060.0, 1012.0], 0.65, 0),  # right fragment ("GC")
        ([1012.0, 1000.0, 1024.0, 1012.0], 0.54, 1),  # left fragment ("8")
        ([660.0, 1000.0, 720.0, 1014.0], 0.78, 2),  # neighboring car full plate
    ]
    merged = merge_colinear_vehicle_fragments(fused, vehicles)
    assert len(merged) == 2
    split_union = next(b for b, _, _ in merged if b[0] > 900.0)
    assert split_union == [1012.0, 998.0, 1060.0, 1012.0]


def test_quality_filter_keeps_edge_clipped_exiting_plate() -> None:
    """Exiting plates clipped by left/right frame edges should not be dropped early."""
    frame = np.zeros((200, 400, 3), dtype=np.uint8)
    # Sharp checkerboard across the frame
    frame[::2, ::2] = 255

    dets = [
        # Right-edge exiting plate: w=12 (<18), aspect=12/20=0.6 (<0.85) -> KEEP
        Detection("plate", [388.0, 80.0, 400.0, 100.0], 0.65),
        # Left-edge exiting plate: w=16, h=40, aspect=0.4 (<0.85) -> KEEP
        Detection("plate", [0.0, 80.0, 16.0, 120.0], 0.70),
        # Interior tiny/narrow box of same size -> REJECT
        Detection("plate", [180.0, 80.0, 192.0, 100.0], 0.75),
    ]
    kept = filter_detections(frame, dets)
    assert len(kept) == 2
    assert all(d.box[0] <= 4.0 or d.box[2] >= 396.0 for d in kept)


def test_vehicle_anchored_extrapolates_exiting_plate_to_frame_edge() -> None:
    """Vehicle-anchored tracks should extrapolate exiting plates until they leave the frame."""
    tracker = MultiTargetTracker(width=1080, height=1920)
    # Car & plate move right at +8 px/frame and exit right edge around f=23..26
    for f in range(21):
        px1 = 900.0 + f * 8.0  # f=20 -> x1=1060, x2=1080 (20px still visible)
        px2 = min(1080.0, px1 + 60.0)
        vx1 = px1 - 60.0
        vx2 = min(1080.0, px1 + 140.0)
        tracker.update(
            f,
            [Detection("plate", [px1, 1000.0, px2, 1020.0], 0.78)],
            vehicles=[[vx1, 920.0, vx2, 1060.0]],
        )

    tracks, _, _ = tracker.finalize(total_frames=60)
    assert len(tracks) == 1
    kfs = tracks[0]["keyframes"]
    # At f=20 x1=1060 (+8 px/f): f=21 (1068), f=22 (1076, 4px left), f=23 (1084 -> off-screen)
    assert kfs[-1]["frame"] == 22
    assert kfs[-1]["box"][2] == 1.0


def test_plate_survives_fragmented_vehicle_tracks() -> None:
    """Regression test for IMG_0624 v25: small plate spanning fragmented vehicle IDs is kept."""
    tracker = MultiTargetTracker(width=1080, height=1920)
    # Plate observed on 3 segments of 8 frames each (total 24 obs), separated by 11-frame gaps
    # (<= TRACK_MAX_GAP=15 keeps 1 plate track; > VEHICLE_TRACK_MAX_GAP=10 splits into 3 vehicles)
    obs_frames = list(range(0, 8)) + list(range(19, 27)) + list(range(38, 46))
    for f in obs_frames:
        pbox = [500.0, 980.0, 530.0, 992.0]
        vbox = [480.0, 900.0, 550.0, 1020.0]
        tracker.update(f, [Detection("plate", pbox, 0.72)], vehicles=[vbox])

    # Confirm 3 separate vehicle tracks were created (each has only 8/24 = 33% < 50% votes)
    tracks, _, _ = tracker.finalize(total_frames=50)
    assert len(tracker.get_vehicle_tracks(total_frames=50)) == 3
    assert len(tracks) == 1
    assert tracks[0]["keyframes"][0]["frame"] <= 0
    assert tracks[0]["keyframes"][-1]["frame"] >= 45


def test_small_background_plate_outside_vehicles_still_dropped() -> None:
    """Small plate detections outside all vehicle boxes should still be filtered out."""
    tracker = MultiTargetTracker(width=1080, height=1920)
    for f in range(15):
        vbox = [100.0, 900.0, 260.0, 1040.0]
        # Small false-positive plate far away from the vehicle (w=30 < 80)
        pbox = [700.0, 400.0, 730.0, 412.0]
        tracker.update(f, [Detection("plate", pbox, 0.75)], vehicles=[vbox])

    tracks, _, _ = tracker.finalize(total_frames=15)
    assert tracks == []


def test_hysteresis_keeps_small_early_frames_when_track_grows() -> None:
    """Early 15x5 px detections survive if the track later reaches >= 18x6 px."""
    frame = np.zeros((1920, 1080, 3), dtype=np.uint8)
    frame[::2, ::2] = 255
    tracker = MultiTargetTracker(width=1080, height=1920)

    for f in range(12):
        # Frames 0..3: 15x5 px (< 18x6, >= 14x4); frames 4..11: grows to 26x9 px
        w, h = (15.0, 5.0) if f < 4 else (26.0, 9.0)
        x = 500.0 + f * 3.0
        dets = filter_detections(frame, [Detection("plate", [x, 950.0, x + w, 950.0 + h], 0.65)])
        assert len(dets) == 1
        tracker.update(f, dets, vehicles=[[x - 30.0, 890.0, x + 60.0, 1010.0]])

    tracks, _, _ = tracker.finalize(total_frames=20)
    assert len(tracks) == 1
    assert tracks[0]["keyframes"][0]["frame"] == 0


def test_hysteresis_drops_track_never_reaching_peak_size() -> None:
    """A track that stays at 15x5 px (< 18x6 px) for its entire life is dropped in finalize()."""
    frame = np.zeros((1920, 1080, 3), dtype=np.uint8)
    frame[::2, ::2] = 255
    tracker = MultiTargetTracker(width=1080, height=1920)

    for f in range(10):
        x = 500.0 + f * 2.0
        dets = filter_detections(frame, [Detection("plate", [x, 950.0, x + 15.0, 955.0], 0.75)])
        assert len(dets) == 1
        tracker.update(f, dets, vehicles=[[x - 30.0, 890.0, x + 60.0, 1010.0]])

    tracks, _, _ = tracker.finalize(total_frames=20)
    assert tracks == []


def test_quality_filter_rejects_oversized_building_and_gantry_boxes() -> None:
    """Regression test for IMG_0719 #13 & IMG_0804 #2: giant boxes (>0.22W / >0.08H) are dropped."""
    frame = np.zeros((1920, 1080, 3), dtype=np.uint8)
    frame[::2, ::2] = 255

    dets = [
        # IMG_0719 #13 style building facade: 312x272 px (> 237.6x153.6) -> REJECT
        Detection("plate", [450.0, 780.0, 762.0, 1052.0], 0.46),
        # IMG_0804 #2 style traffic gantry: 440x255 px -> REJECT
        Detection("plate", [230.0, 720.0, 670.0, 975.0], 0.69),
        # Normal close-up real plate: 165x55 px -> KEEP
        Detection("plate", [400.0, 950.0, 565.0, 1005.0], 0.82),
    ]
    kept = filter_detections(frame, dets)
    assert len(kept) == 1
    assert kept[0].box == [400.0, 950.0, 565.0, 1005.0]


def test_corroborated_flip_rejects_isolated_background_hallucinations() -> None:
    """Flip-TTA boxes outside vehicles with no positive overlap are rejected."""
    from core.detectors.plate_detector import PlateDetector

    vehs = [[800.0, 900.0, 980.0, 1050.0]]
    pos = [[400.0, 950.0, 480.0, 975.0]]

    # 1. Isolated background flip box far from vehicles and positive boxes -> False
    assert PlateDetector._is_corroborated_flip([230.0, 720.0, 670.0, 975.0], vehs, pos) is False
    # 2. Flip box inside a detected vehicle -> True
    assert PlateDetector._is_corroborated_flip([860.0, 990.0, 910.0, 1005.0], vehs, pos) is True
    # 3. Flip box overlapping a positive full-frame detection -> True
    assert PlateDetector._is_corroborated_flip([405.0, 952.0, 482.0, 976.0], [], pos) is True


def test_plate_detector_defaults_to_crop_only_and_supports_full_frame_flag(monkeypatch) -> None:
    """By default PlateDetector runs plate inference only on vehicle crops (0 calls if no cars)."""
    import core.detectors.plate_detector as pd_mod
    from core.detectors.plate_detector import PlateDetector

    class _DummySession:
        def get_inputs(self):
            return [type("In", (), {"name": "images"})()]

    monkeypatch.setattr(pd_mod, "create_session", lambda *_a, **_kw: _DummySession())

    det = PlateDetector()  # default: high_precision=True, full_frame=False, flip_tta=False
    plate_calls: list[tuple[int, int]] = []
    fake_vehicles: list[list[float]] = []

    monkeypatch.setattr(det, "_detect_vehicles", lambda _f: list(fake_vehicles))
    monkeypatch.setattr(
        det,
        "_run_plate",
        lambda img: plate_calls.append(img.shape[:2]) or [(0.8, [10.0, 50.0, 50.0, 62.0])],
    )

    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

    # 1. Empty street (0 vehicles) -> 0 plate model runs, 0 background false positives
    ctx0: dict = {}
    assert det.detect(frame, ctx0) == []
    assert len(plate_calls) == 0

    # 2. Frame with 2 vehicles -> exactly 2 crop runs (no full, no flip)
    fake_vehicles = [[200.0, 400.0, 400.0, 600.0], [700.0, 420.0, 900.0, 620.0]]
    ctx2: dict = {}
    out = det.detect(frame, ctx2)
    assert len(plate_calls) == 2
    assert len(out) == 2
    assert all(d.source == "crop" for d in out)

    # 3. Explicit full_frame=True adds 1 full-frame pass
    plate_calls.clear()
    det_ff = PlateDetector(full_frame=True)
    monkeypatch.setattr(det_ff, "_detect_vehicles", lambda _f: list(fake_vehicles))
    monkeypatch.setattr(
        det_ff,
        "_run_plate",
        lambda img: plate_calls.append(img.shape[:2]) or [],
    )
    det_ff.detect(frame, {})
    assert len(plate_calls) == 3
