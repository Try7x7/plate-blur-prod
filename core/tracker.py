"""Pure NumPy + SciPy lightweight ByteTrack, interpolation, and keyframe simplification."""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

import config
from core.cmc import warp_box, warp_velocity
from core.detectors.base import Detection
from core.smoothing import reject_relative_outliers, smooth_dense_track


def _iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix [len(a), len(b)] for xyxy boxes."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    xx1 = np.maximum(boxes_a[:, 0:1], boxes_b[:, 0:1].T)
    yy1 = np.maximum(boxes_a[:, 1:2], boxes_b[:, 1:2].T)
    xx2 = np.minimum(boxes_a[:, 2:3], boxes_b[:, 2:3].T)
    yy2 = np.minimum(boxes_a[:, 3:4], boxes_b[:, 3:4].T)
    inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
    area_a = np.maximum(0.0, boxes_a[:, 2:3] - boxes_a[:, 0:1]) * np.maximum(
        0.0, boxes_a[:, 3:4] - boxes_a[:, 1:2]
    )
    area_b = np.maximum(0.0, boxes_b[:, 2:3] - boxes_b[:, 0:1]) * np.maximum(
        0.0, boxes_b[:, 3:4] - boxes_b[:, 1:2]
    )
    union = area_a + area_b.T - inter
    return np.divide(inter, union, out=np.zeros_like(inter, dtype=np.float32), where=union > 0)


def _center_dist_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    ca = np.stack([(boxes_a[:, 0] + boxes_a[:, 2]) * 0.5, (boxes_a[:, 1] + boxes_a[:, 3]) * 0.5], 1)
    cb = np.stack([(boxes_b[:, 0] + boxes_b[:, 2]) * 0.5, (boxes_b[:, 1] + boxes_b[:, 3]) * 0.5], 1)
    diff = ca[:, None, :] - cb[None, :, :]
    return np.hypot(diff[..., 0], diff[..., 1])


@dataclass
class _ActiveTrack:
    track_id: int
    category: str
    observations: dict[int, list[float]] = field(default_factory=dict)
    confs: list[float] = field(default_factory=list)
    last_frame: int = 0
    vx: float = 0.0
    vy: float = 0.0
    pred_box: list[float] = field(default_factory=list)

    def apply_cmc(self, affine: np.ndarray) -> None:
        """Propagate last camera-compensated reference box & velocity by current frame CMC."""
        if self.pred_box:
            self.pred_box = warp_box(self.pred_box, affine)
        self.vx, self.vy = warp_velocity(self.vx, self.vy, affine)

    def add(self, frame_idx: int, box: list[float], conf: float) -> None:
        if self.observations:
            dt = max(1, frame_idx - self.last_frame)
            ref_box = self.pred_box if self.pred_box else self.observations[self.last_frame]
            pcx = (ref_box[0] + ref_box[2]) * 0.5
            pcy = (ref_box[1] + ref_box[3]) * 0.5
            ncx = (box[0] + box[2]) * 0.5
            ncy = (box[1] + box[3]) * 0.5
            inst_vx = (ncx - pcx) / dt
            inst_vy = (ncy - pcy) / dt
            self.vx = 0.6 * inst_vx + 0.4 * self.vx
            self.vy = 0.6 * inst_vy + 0.4 * self.vy
        self.observations[frame_idx] = list(box)
        self.pred_box = list(box)
        self.confs.append(conf)
        self.last_frame = frame_idx

    def predict(self, frame_idx: int) -> list[float]:
        dt = max(0, frame_idx - self.last_frame)
        b = self.pred_box if self.pred_box else self.observations[self.last_frame]
        dx = self.vx * dt
        dy = self.vy * dt
        return [b[0] + dx, b[1] + dy, b[2] + dx, b[3] + dy]


def _associate(
    tracks: list[_ActiveTrack],
    dets: list[Detection],
    frame_idx: int,
    iou_thres: float = 0.20,
    dist_ratio_thres: float = 1.2,
    min_iou_for_dist: float = 0.0,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    if not tracks or not dets:
        return [], list(range(len(tracks))), list(range(len(dets)))

    t_boxes = np.array([t.predict(frame_idx) for t in tracks], dtype=np.float32)
    d_boxes = np.array([d.box for d in dets], dtype=np.float32)
    ious = _iou_matrix(t_boxes, d_boxes)
    dists = _center_dist_matrix(t_boxes, d_boxes)
    t_widths = np.maximum(16.0, t_boxes[:, 2] - t_boxes[:, 0])
    norm_dists = dists / t_widths[:, None]

    valid = (ious >= iou_thres) | (
        (norm_dists <= dist_ratio_thres) & (ious >= min_iou_for_dist)
    )
    # Hybrid DIoU-style cost resolves degeneracy when multiple small boxes have IoU == 0
    cost = (1.0 - ious) + 0.25 * np.minimum(norm_dists, 4.0)
    cost = np.where(valid, cost, 1e4)
    row_ind, col_ind = linear_sum_assignment(cost)

    matched: list[tuple[int, int]] = []
    unmatched_t = set(range(len(tracks)))
    unmatched_d = set(range(len(dets)))

    for r, c in zip(row_ind, col_ind, strict=True):
        if valid[r, c]:
            matched.append((int(r), int(c)))
            unmatched_t.discard(int(r))
            unmatched_d.discard(int(c))

    return matched, sorted(unmatched_t), sorted(unmatched_d)


def _clamp_pixel_box(box: list[float], width: int, height: int) -> list[float]:
    x1 = float(np.clip(box[0], 0.0, width - 1))
    y1 = float(np.clip(box[1], 0.0, height - 1))
    x2 = float(np.clip(box[2], x1 + 1.0, width))
    y2 = float(np.clip(box[3], y1 + 1.0, height))
    return [x1, y1, x2, y2]


def _extrapolate_ends(
    dense: dict[int, list[float]],
    width: int,
    height: int,
    total_frames: int,
    base_frames: int = config.TRACK_EXTRAPOLATE_FRAMES,
    exit_max_frames: int = 12,
) -> None:
    """Extrapolate track head/tail in-place using local velocity.

    Stops immediately once the box slides off-screen. When a track is actively
    exiting (or entering) across a frame edge, extrapolates up to `exit_max_frames`
    until the plate leaves the frame completely instead of cutting off early.
    """
    if base_frames <= 0:
        return
    frames = sorted(dense)
    if len(frames) < 2:
        return

    edge = 4.0
    max_steps = max(base_frames, exit_max_frames)

    def _is_visible(box: list[float]) -> bool:
        vx1 = max(0.0, box[0])
        vy1 = max(0.0, box[1])
        vx2 = min(float(width), box[2])
        vy2 = min(float(height), box[3])
        return (vx2 - vx1) >= 3.0 and (vy2 - vy1) >= 3.0

    def _moving_out_at_edge(box: list[float], vel: list[float]) -> bool:
        return (
            (box[2] >= width - edge and vel[0] > 0.5)
            or (box[0] <= edge and vel[2] < -0.5)
            or (box[3] >= height - edge and vel[1] > 0.5)
            or (box[1] <= edge and vel[3] < -0.5)
        )

    # Head extrapolation (backward in time, velocity negated)
    head_f = frames[: min(5, len(frames))]
    dt_h = head_f[-1] - head_f[0]
    if 0 < dt_h <= 12:
        b_h0 = np.array(dense[head_f[0]], dtype=np.float32)
        b_h1 = np.array(dense[head_f[-1]], dtype=np.float32)
        v_back = ((b_h0 - b_h1) / dt_h).tolist()
        start_box = dense[frames[0]]
        for step in range(1, max_steps + 1):
            f = frames[0] - step
            if f < 0:
                break
            raw_box = [start_box[i] + v_back[i] * step for i in range(4)]
            if not _is_visible(raw_box):
                break
            if step > base_frames and not _moving_out_at_edge(raw_box, v_back):
                break
            dense[f] = _clamp_pixel_box(raw_box, width, height)

    # Tail extrapolation (forward in time)
    tail_f = frames[-min(5, len(frames)) :]
    dt_t = tail_f[-1] - tail_f[0]
    if 0 < dt_t <= 12:
        b_t0 = np.array(dense[tail_f[0]], dtype=np.float32)
        b_t1 = np.array(dense[tail_f[-1]], dtype=np.float32)
        v_fwd = ((b_t1 - b_t0) / dt_t).tolist()
        end_box = dense[frames[-1]]
        for step in range(1, max_steps + 1):
            f = frames[-1] + step
            if total_frames > 0 and f >= total_frames:
                break
            raw_box = [end_box[i] + v_fwd[i] * step for i in range(4)]
            if not _is_visible(raw_box):
                break
            if step > base_frames and not _moving_out_at_edge(raw_box, v_fwd):
                break
            dense[f] = _clamp_pixel_box(raw_box, width, height)


def fill_and_extrapolate(
    observations: dict[int, list[float]],
    width: int,
    height: int,
    total_frames: int,
    max_gap: int = config.TRACK_MAX_GAP,
    extrapolate_frames: int = config.TRACK_EXTRAPOLATE_FRAMES,
) -> dict[int, list[float]]:
    """Linearly interpolate gaps <= max_gap and extrapolate head/tail using velocity."""
    frames = sorted(observations)
    if not frames:
        return {}

    dense: dict[int, list[float]] = {f: list(observations[f]) for f in frames}

    # Linear interpolation for gaps <= max_gap
    for f0, f1 in zip(frames, frames[1:], strict=False):
        gap = f1 - f0
        if 1 < gap <= max_gap:
            b0 = np.array(observations[f0], dtype=np.float32)
            b1 = np.array(observations[f1], dtype=np.float32)
            for f in range(f0 + 1, f1):
                alpha = (f - f0) / gap
                dense[f] = ((1.0 - alpha) * b0 + alpha * b1).tolist()

    if extrapolate_frames > 0:
        _extrapolate_ends(dense, width, height, total_frames, base_frames=extrapolate_frames)

    return dense


def _rdp_segment(
    seg_frames: list[int],
    dense: dict[int, list[float]],
    epsilon_px: float,
    max_span: int,
) -> list[int]:
    """4D Ramer-Douglas-Peucker simplification with bounded L_inf pixel error and max span."""
    if len(seg_frames) <= 2:
        return list(seg_frames)

    pts = np.array([dense[f] for f in seg_frames], dtype=np.float64)
    ts = np.array(seg_frames, dtype=np.float64)
    keep_mask = np.zeros(len(seg_frames), dtype=bool)
    keep_mask[0] = True
    keep_mask[-1] = True

    stack: list[tuple[int, int]] = [(0, len(seg_frames) - 1)]
    while stack:
        i0, i1 = stack.pop()
        if i1 - i0 <= 1:
            continue
        t0, t1 = ts[i0], ts[i1]
        dt = max(1.0, t1 - t0)
        alphas = ((ts[i0 + 1 : i1] - t0) / dt)[:, None]
        interp = (1.0 - alphas) * pts[i0] + alphas * pts[i1]
        errs = np.max(np.abs(pts[i0 + 1 : i1] - interp), axis=1)
        rel_idx = int(np.argmax(errs))
        max_err = float(errs[rel_idx])

        if max_err > epsilon_px:
            split = i0 + 1 + rel_idx
            keep_mask[split] = True
            stack.append((i0, split))
            stack.append((split, i1))
        elif (t1 - t0) > max_span:
            split = (i0 + i1) // 2
            keep_mask[split] = True
            stack.append((i0, split))
            stack.append((split, i1))

    return [seg_frames[i] for i in range(len(seg_frames)) if keep_mask[i]]


def simplify_to_keyframes(
    dense: dict[int, list[float]],
    width: int,
    height: int,
    stride: int = config.KEYFRAME_STRIDE,
    turn_tol_px: float = 1.5,
) -> list[dict[str, Any]]:
    """Downsample dense frame boxes via 4D RDP with strict bounded error and max gap cap."""
    frames = sorted(dense)
    if not frames:
        return []

    segments: list[list[int]] = [[frames[0]]]
    for f in frames[1:]:
        if f - segments[-1][-1] > 1:
            segments.append([f])
        else:
            segments[-1].append(f)

    max_span = max(stride, config.TRACK_MAX_GAP)
    kept_frames: list[int] = []
    for seg in segments:
        kept_frames.extend(_rdp_segment(seg, dense, epsilon_px=turn_tol_px, max_span=max_span))

    keyframes: list[dict[str, Any]] = []
    for f in kept_frames:
        bx1, by1, bx2, by2 = dense[f]
        keyframes.append(
            {
                "frame": int(f),
                "box": [
                    round(float(np.clip(bx1 / width, 0.0, 1.0)), 6),
                    round(float(np.clip(by1 / height, 0.0, 1.0)), 6),
                    round(float(np.clip(bx2 / width, 0.0, 1.0)), 6),
                    round(float(np.clip(by2 / height, 0.0, 1.0)), 6),
                ],
            }
        )
    return keyframes


def interpolate_box_at_frame(
    keyframes: list[dict[str, Any]],
    frame_idx: int,
    max_gap: int | None = config.TRACK_MAX_GAP + 1,
) -> list[float] | None:
    """Interpolate normalized [x1, y1, x2, y2] at `frame_idx` from sorted keyframes."""
    if not keyframes:
        return None
    if frame_idx < keyframes[0]["frame"] or frame_idx > keyframes[-1]["frame"]:
        return None
    i = bisect_left(keyframes, frame_idx, key=lambda kf: kf["frame"])
    kf = keyframes[i]
    if kf["frame"] == frame_idx:
        return list(kf["box"])
    prev = keyframes[i - 1]
    gap = kf["frame"] - prev["frame"]
    if max_gap is not None and gap > max_gap:
        return None
    alpha = (frame_idx - prev["frame"]) / gap
    return [(1.0 - alpha) * prev["box"][j] + alpha * kf["box"][j] for j in range(4)]


class MultiTargetTracker:
    """Category-grouped lightweight ByteTrack with quality review diagnostics."""

    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self._next_id = 1
        self._tracks_by_cat: dict[str, list[_ActiveTrack]] = {}
        self._vehicle_tracks: list[_ActiveTrack] = []

    def update(
        self,
        frame_idx: int,
        detections: list[Detection],
        vehicles: list[list[float]] | None = None,
        cmc_affine: np.ndarray | None = None,
    ) -> None:
        # Step 0: Propagate all active/lost track states by current frame camera motion (CMC)
        if cmc_affine is not None:
            for pool in self._tracks_by_cat.values():
                for t in pool:
                    if frame_idx - t.last_frame <= config.TRACK_MAX_GAP:
                        t.apply_cmc(cmc_affine)
            for vt in self._vehicle_tracks:
                if frame_idx - vt.last_frame <= config.VEHICLE_TRACK_MAX_GAP:
                    vt.apply_cmc(cmc_affine)

        by_cat: dict[str, list[Detection]] = {}
        for det in detections:
            by_cat.setdefault(det.category, []).append(det)

        for cat, cat_dets in by_cat.items():
            pool = self._tracks_by_cat.setdefault(cat, [])
            active = [t for t in pool if frame_idx - t.last_frame <= config.TRACK_MAX_GAP]
            high = [d for d in cat_dets if d.conf >= config.TRACK_HIGH_CONF]
            low = [d for d in cat_dets if config.TRACK_LOW_CONF <= d.conf < config.TRACK_HIGH_CONF]

            matched_hi, unm_t, unm_d_hi = _associate(active, high, frame_idx)
            for ti, di in matched_hi:
                active[ti].add(frame_idx, high[di].box, high[di].conf)

            rem_tracks = [active[ti] for ti in unm_t]
            matched_lo, _, unm_d_lo = _associate(rem_tracks, low, frame_idx)
            for rti, di in matched_lo:
                rem_tracks[rti].add(frame_idx, low[di].box, low[di].conf)

            for di in unm_d_hi:
                tr = _ActiveTrack(track_id=self._next_id, category=cat)
                self._next_id += 1
                tr.add(frame_idx, high[di].box, high[di].conf)
                pool.append(tr)

            for di in unm_d_lo:
                tr = _ActiveTrack(track_id=self._next_id, category=cat)
                self._next_id += 1
                tr.add(frame_idx, low[di].box, low[di].conf)
                pool.append(tr)

        # Track vehicles for needs_review diagnostics and vehicle-anchored plate bridging
        if vehicles:
            v_dets = [Detection(category="vehicle", box=v, conf=1.0) for v in vehicles]
            v_active = [
                t
                for t in self._vehicle_tracks
                if frame_idx - t.last_frame <= config.VEHICLE_TRACK_MAX_GAP
            ]
            matched_v, _, unm_v = _associate(
                v_active,
                v_dets,
                frame_idx,
                iou_thres=0.35,
                dist_ratio_thres=0.25,
                min_iou_for_dist=0.20,
            )
            for ti, di in matched_v:
                v_active[ti].add(frame_idx, v_dets[di].box, 1.0)
            for di in unm_v:
                vt = _ActiveTrack(track_id=len(self._vehicle_tracks) + 1, category="vehicle")
                vt.add(frame_idx, v_dets[di].box, 1.0)
                self._vehicle_tracks.append(vt)

    def _dedupe_vehicle_tracks(self) -> list[_ActiveTrack]:
        """Deduplicate overlapping vehicle tracks (e.g. car/truck on the same vehicle)."""
        valid = [vt for vt in self._vehicle_tracks if len(vt.observations) >= 2]
        if len(valid) <= 1:
            return valid
        ordered = sorted(valid, key=lambda t: len(t.observations), reverse=True)
        kept: list[_ActiveTrack] = []
        for cand in ordered:
            c_frames = set(cand.observations)
            merged = False
            for base in kept:
                shared = sorted(c_frames & set(base.observations))
                if not shared or len(shared) / len(c_frames) < 0.60:
                    continue
                step = max(1, len(shared) // 20)
                ious = [
                    self._box_iou_norm(base.observations[f], cand.observations[f])
                    for f in shared[::step]
                ]
                if ious and float(np.mean(ious)) >= 0.65:
                    # Merge any non-overlapping frames from shorter track into longer track
                    for f, box in cand.observations.items():
                        if f not in base.observations:
                            base.observations[f] = box
                    base.last_frame = max(base.last_frame, cand.last_frame)
                    merged = True
                    break
            if not merged:
                kept.append(cand)
        return kept

    def _build_dense_vehicles(self, total_frames: int) -> dict[int, dict[int, list[float]]]:
        self._vehicle_tracks = self._dedupe_vehicle_tracks()
        dense_map: dict[int, dict[int, list[float]]] = {}
        for vt in self._vehicle_tracks:
            if len(vt.observations) < 2:
                continue
            dense_map[vt.track_id] = fill_and_extrapolate(
                vt.observations,
                self.width,
                self.height,
                total_frames,
                max_gap=config.VEHICLE_TRACK_MAX_GAP,
                extrapolate_frames=0,
            )
        return dense_map

    def _find_parent_vehicle(
        self,
        tr: _ActiveTrack,
        dense_vehicles: dict[int, dict[int, list[float]]],
    ) -> tuple[int | None, tuple[float, float]]:
        """Find dominant vehicle_id containing this plate track and its mean relative center."""
        votes: dict[int, list[tuple[float, float]]] = {}
        for f_idx, pbox in tr.observations.items():
            pcx = (pbox[0] + pbox[2]) * 0.5
            pcy = (pbox[1] + pbox[3]) * 0.5
            best_vid: int | None = None
            best_area = float("inf")
            best_rel = (0.5, 0.5)
            for vid, vframes in dense_vehicles.items():
                vbox = vframes.get(f_idx)
                if vbox is None:
                    continue
                if vbox[0] <= pcx <= vbox[2] and vbox[1] <= pcy <= vbox[3]:
                    vw = max(1.0, vbox[2] - vbox[0])
                    vh = max(1.0, vbox[3] - vbox[1])
                    area = vw * vh
                    if area < best_area:
                        best_area = area
                        best_vid = vid
                        best_rel = ((pcx - vbox[0]) / vw, (pcy - vbox[1]) / vh)
            if best_vid is not None:
                votes.setdefault(best_vid, []).append(best_rel)

        if not votes:
            return None, (0.5, 0.5)
        best_vid, rels = max(votes.items(), key=lambda kv: len(kv[1]))
        if len(rels) < max(1, int(len(tr.observations) * 0.5)):
            return None, (0.5, 0.5)
        mean_rx = float(np.mean([r[0] for r in rels]))
        mean_ry = float(np.mean([r[1] for r in rels]))
        return best_vid, (mean_rx, mean_ry)

    @staticmethod
    def _vehicle_coverage(
        tr: _ActiveTrack,
        dense_vehicles: dict[int, dict[int, list[float]]],
        margin: float = 4.0,
    ) -> tuple[int, float]:
        """Count observations whose center falls inside any tracked vehicle box."""
        if not tr.observations or not dense_vehicles:
            return 0, 0.0
        hits = 0
        for f_idx, pbox in tr.observations.items():
            pcx = (pbox[0] + pbox[2]) * 0.5
            pcy = (pbox[1] + pbox[3]) * 0.5
            for vframes in dense_vehicles.values():
                vbox = vframes.get(f_idx)
                if vbox is None:
                    continue
                if (
                    vbox[0] - margin <= pcx <= vbox[2] + margin
                    and vbox[1] - margin <= pcy <= vbox[3] + margin
                ):
                    hits += 1
                    break
        return hits, hits / len(tr.observations)

    def _is_edge_clipped(self, vbox: list[float], margin: float = 4.0) -> bool:
        return (
            vbox[0] <= margin
            or vbox[1] <= margin
            or vbox[2] >= self.width - margin
            or vbox[3] >= self.height - margin
        )

    @staticmethod
    def _aspect_similar(v_ref: list[float], v_cur: list[float], max_ratio: float = 1.45) -> bool:
        ar_ref = max(1.0, v_ref[2] - v_ref[0]) / max(1.0, v_ref[3] - v_ref[1])
        ar_cur = max(1.0, v_cur[2] - v_cur[0]) / max(1.0, v_cur[3] - v_cur[1])
        ratio = max(ar_ref, ar_cur) / max(1e-6, min(ar_ref, ar_cur))
        return ratio <= max_ratio

    @staticmethod
    def _is_pixel_continuous(
        f: int,
        sorted_frames: list[int],
        observations: dict[int, list[float]],
    ) -> bool:
        """True if observations[f] aligns smoothly in pixel space with immediate neighbors."""
        idx = sorted_frames.index(f)
        prev_f = sorted_frames[idx - 1] if idx > 0 else None
        next_f = sorted_frames[idx + 1] if idx + 1 < len(sorted_frames) else None
        b = observations[f]
        cx = (b[0] + b[2]) * 0.5
        cy = (b[1] + b[3]) * 0.5
        pw = max(1.0, b[2] - b[0])
        tol = max(6.0, 0.22 * pw)

        if prev_f is not None and next_f is not None and (next_f - prev_f) <= 6:
            bp = observations[prev_f]
            bn = observations[next_f]
            alpha = (f - prev_f) / max(1, next_f - prev_f)
            exp_cx = (1.0 - alpha) * (bp[0] + bp[2]) * 0.5 + alpha * (bn[0] + bn[2]) * 0.5
            exp_cy = (1.0 - alpha) * (bp[1] + bp[3]) * 0.5 + alpha * (bn[1] + bn[3]) * 0.5
            exp_w = max(1.0, (1.0 - alpha) * (bp[2] - bp[0]) + alpha * (bn[2] - bn[0]))
            dist = float(np.hypot(cx - exp_cx, cy - exp_cy))
            return dist <= tol and (0.70 <= pw / exp_w <= 1.42)
        return False

    def _merge_vehicle_plate_tracks(
        self,
        plate_tracks: list[_ActiveTrack],
        dense_vehicles: dict[int, dict[int, list[float]]],
    ) -> list[tuple[_ActiveTrack, int | None]]:
        """Merge fragmented plate tracks anchored to the same vehicle & relative region."""
        anchored: dict[int, list[tuple[_ActiveTrack, tuple[float, float]]]] = {}
        unanchored: list[tuple[_ActiveTrack, int | None]] = []

        for tr in plate_tracks:
            vid, mean_rel = self._find_parent_vehicle(tr, dense_vehicles)
            if vid is None:
                unanchored.append((tr, None))
            else:
                anchored.setdefault(vid, []).append((tr, mean_rel))

        merged_out: list[tuple[_ActiveTrack, int | None]] = list(unanchored)
        for vid, items in anchored.items():
            vframes = dense_vehicles.get(vid, {})
            items.sort(key=lambda item: min(item[0].observations))
            clusters: list[tuple[_ActiveTrack, tuple[float, float]]] = []
            for tr, rel in items:
                merged = False
                tr_start = min(tr.observations)
                for idx, (base_tr, base_rel) in enumerate(clusters):
                    base_end = max(base_tr.observations)
                    gap = tr_start - base_end
                    if not (-3 <= gap <= config.VEHICLE_ANCHOR_MAX_GAP):
                        continue
                    vb_end = vframes.get(base_end)
                    vb_start = vframes.get(tr_start)
                    if vb_end is None or vb_start is None:
                        continue
                    if self._is_edge_clipped(vb_end) or self._is_edge_clipped(vb_start):
                        continue
                    if not self._aspect_similar(vb_end, vb_start, max_ratio=1.35):
                        continue
                    p_end = base_tr.observations[base_end]
                    p_start = tr.observations[tr_start]
                    rx_end = ((p_end[0] + p_end[2]) * 0.5 - vb_end[0]) / max(
                        1.0, vb_end[2] - vb_end[0]
                    )
                    ry_end = ((p_end[1] + p_end[3]) * 0.5 - vb_end[1]) / max(
                        1.0, vb_end[3] - vb_end[1]
                    )
                    rx_start = ((p_start[0] + p_start[2]) * 0.5 - vb_start[0]) / max(
                        1.0, vb_start[2] - vb_start[0]
                    )
                    ry_start = ((p_start[1] + p_start[3]) * 0.5 - vb_start[1]) / max(
                        1.0, vb_start[3] - vb_start[1]
                    )
                    if abs(rx_start - rx_end) <= 0.18 and abs(ry_start - ry_end) <= 0.18:
                        base_tr.observations.update(tr.observations)
                        base_tr.confs.extend(tr.confs)
                        base_tr.last_frame = max(base_tr.last_frame, tr.last_frame)
                        clusters[idx] = (
                            base_tr,
                            ((base_rel[0] + rel[0]) * 0.5, (base_rel[1] + rel[1]) * 0.5),
                        )
                        merged = True
                        break
                if not merged:
                    clusters.append((tr, rel))
            for tr, _ in clusters:
                merged_out.append((tr, vid))
        return merged_out

    def _fill_vehicle_anchored(
        self,
        observations: dict[int, list[float]],
        vframes: dict[int, list[float]],
        total_frames: int,
    ) -> dict[int, list[float]]:
        """Fill plate gaps & head/tail by projecting relative coords onto the parent vehicle."""
        frames = sorted(observations)
        if not frames:
            return {}

        rel_obs: dict[int, list[float]] = {}
        for f in frames:
            vbox = vframes.get(f)
            if vbox is None:
                continue
            vw = max(1.0, vbox[2] - vbox[0])
            vh = max(1.0, vbox[3] - vbox[1])
            p = observations[f]
            rcx = ((p[0] + p[2]) * 0.5 - vbox[0]) / vw
            rcy = ((p[1] + p[3]) * 0.5 - vbox[1]) / vh
            if not (0.03 <= rcx <= 0.97 and 0.08 <= rcy <= 0.97):
                continue
            rel_obs[f] = [
                (p[0] - vbox[0]) / vw,
                (p[1] - vbox[1]) / vh,
                (p[2] - vbox[0]) / vw,
                (p[3] - vbox[1]) / vh,
            ]

        def _project(rel: list[float], vbox: list[float]) -> list[float] | None:
            vw = max(1.0, vbox[2] - vbox[0])
            vh = max(1.0, vbox[3] - vbox[1])
            box = [
                vbox[0] + rel[0] * vw,
                vbox[1] + rel[1] * vh,
                vbox[0] + rel[2] * vw,
                vbox[1] + rel[3] * vh,
            ]
            clamped = _clamp_pixel_box(box, self.width, self.height)
            if (clamped[2] - clamped[0]) < 6.0 or (clamped[3] - clamped[1]) < 4.0:
                return None
            return clamped

        # Reject vehicle-relative outliers (Hampel) before canonical size & interpolation,
        # but NEVER delete observations whose own pixel trajectory is smooth (vehicle jitter!)
        interior_rels = {
            f: r
            for f, r in rel_obs.items()
            if f in vframes and not self._is_edge_clipped(vframes[f])
        }
        cleaned_interior = reject_relative_outliers(interior_rels)
        cand_outliers = set(interior_rels) - set(cleaned_interior)
        dropped_outliers: set[int] = set()
        for f in cand_outliers:
            rel_obs.pop(f, None)
            if not self._is_pixel_continuous(f, frames, observations):
                dropped_outliers.add(f)
        interior_rels = cleaned_interior

        if len(interior_rels) >= 3:
            int_frames = sorted(interior_rels)
            all_rws = [interior_rels[f][2] - interior_rels[f][0] for f in int_frames]
            global_canon_rw = float(np.percentile(all_rws, 85))

            for f in int_frames:
                r = interior_rels[f]
                rw = r[2] - r[0]
                rh = r[3] - r[1]
                # Use local window (+/- 90 frames) so 20s perspective changes never warp coordinates
                local = [interior_rels[k] for k in int_frames if abs(k - f) <= 90]
                if len(local) < 3:
                    local = list(interior_rels.values())
                canon_rw = max(
                    float(np.percentile([x[2] - x[0] for x in local], 85)),
                    0.85 * global_canon_rw,
                )
                canon_rh = float(np.percentile([x[3] - x[1] for x in local], 75))

                # Only trigger horizontal recovery on true half-plate collapse (rw < 60% canonical);
                # NEVER pull vertical rcy (tight crop boxes already have accurate vertical center!)
                if rw < 0.60 * canon_rw:
                    full_local = [x for x in local if (x[2] - x[0]) >= 0.75 * canon_rw]
                    if not full_local:
                        full_local = [
                            x
                            for x in interior_rels.values()
                            if (x[2] - x[0]) >= 0.75 * global_canon_rw
                        ]
                    rcx = (r[0] + r[2]) * 0.5
                    rcy = (r[1] + r[3]) * 0.5
                    ref_rcx = (
                        float(np.median([(x[0] + x[2]) * 0.5 for x in full_local]))
                        if full_local
                        else rcx
                    )
                    new_rcx = 0.35 * rcx + 0.65 * ref_rcx
                    new_rw = max(rw, 0.90 * canon_rw)
                    new_rh = max(rh, 0.85 * canon_rh)
                    rel_obs[f] = [
                        new_rcx - new_rw * 0.5,
                        rcy - new_rh * 0.5,
                        new_rcx + new_rw * 0.5,
                        rcy + new_rh * 0.5,
                    ]

        # Stable pixel height before left/right edge exit (prevents vertical shrink on exit)
        interior_frames_sorted = sorted(interior_rels)
        last_interior_h = (
            float(
                observations[interior_frames_sorted[-1]][3]
                - observations[interior_frames_sorted[-1]][1]
            )
            if interior_frames_sorted
            else None
        )

        valid_frames = [f for f in frames if f not in dropped_outliers]
        dense: dict[int, list[float]] = {}
        for f in valid_frames:
            if f in rel_obs and f in vframes and not self._is_edge_clipped(vframes[f]):
                proj = _project(rel_obs[f], vframes[f])
                dense[f] = proj if proj is not None else list(observations[f])
            else:
                box = list(observations[f])
                # Preserve pre-exit height on horizontal left/right edge exit
                if (
                    last_interior_h is not None
                    and f in vframes
                    and (vframes[f][0] <= 4.0 or vframes[f][2] >= self.width - 4.0)
                    and (box[3] - box[1]) < 0.85 * last_interior_h
                ):
                    cy = (box[1] + box[3]) * 0.5
                    box[1] = cy - last_interior_h * 0.5
                    box[3] = cy + last_interior_h * 0.5
                    box = _clamp_pixel_box(box, self.width, self.height)
                dense[f] = box

        for f0, f1 in zip(valid_frames, valid_frames[1:], strict=False):
            gap = f1 - f0
            if gap <= 1:
                continue
            if (
                gap <= config.VEHICLE_ANCHOR_MAX_GAP
                and f0 in rel_obs
                and f1 in rel_obs
                and not self._is_edge_clipped(vframes[f0])
                and not self._is_edge_clipped(vframes[f1])
            ):
                r0 = np.array(rel_obs[f0], dtype=np.float32)
                r1 = np.array(rel_obs[f1], dtype=np.float32)
                for f in range(f0 + 1, f1):
                    vbox = vframes.get(f)
                    if vbox is None or self._is_edge_clipped(vbox):
                        continue
                    alpha = (f - f0) / gap
                    r_interp = ((1.0 - alpha) * r0 + alpha * r1).tolist()
                    proj = _project(r_interp, vbox)
                    if proj is not None:
                        dense[f] = proj
            elif gap <= config.TRACK_MAX_GAP:
                b0 = np.array(observations[f0], dtype=np.float32)
                b1 = np.array(observations[f1], dtype=np.float32)
                for f in range(f0 + 1, f1):
                    alpha = (f - f0) / gap
                    dense[f] = ((1.0 - alpha) * b0 + alpha * b1).tolist()

        max_ext = config.VEHICLE_ANCHOR_EXTEND_FRAMES
        limit = total_frames if max_ext <= 0 else max_ext

        first_f = frames[0]
        if (
            first_f in rel_obs
            and first_f in vframes
            and not self._is_edge_clipped(vframes[first_f])
        ):
            v_ref = vframes[first_f]
            for step in range(1, limit + 1):
                f = first_f - step
                if f < 0 or f not in vframes:
                    break
                if self._is_edge_clipped(vframes[f]) or not self._aspect_similar(v_ref, vframes[f]):
                    break
                proj = _project(rel_obs[first_f], vframes[f])
                if proj is not None:
                    dense[f] = proj

        last_f = frames[-1]
        if last_f in rel_obs and last_f in vframes and not self._is_edge_clipped(vframes[last_f]):
            v_ref = vframes[last_f]
            for step in range(1, limit + 1):
                f = last_f + step
                if (total_frames > 0 and f >= total_frames) or f not in vframes:
                    break
                if self._is_edge_clipped(vframes[f]) or not self._aspect_similar(v_ref, vframes[f]):
                    break
                proj = _project(rel_obs[last_f], vframes[f])
                if proj is not None:
                    dense[f] = proj

        # Velocity-based head/tail extrapolation finishes edge exits where vehicle anchoring stops
        _extrapolate_ends(dense, self.width, self.height, total_frames)

        return dense

    def finalize(self, total_frames: int) -> tuple[list[dict[str, Any]], bool, list[str]]:
        """Filter short/low-conf tracks, interpolate/extrapolate, simplify, and flag review."""
        tracks_out: list[dict[str, Any]] = []
        review_reasons: list[str] = []
        kept_plate_tracks: list[_ActiveTrack] = []
        dense_vehicles = self._build_dense_vehicles(total_frames)

        for cat, pool in self._tracks_by_cat.items():
            # ByteTrack confirmation gate: auto tracks must have >=1 high-confidence detection
            filtered_pool = [
                tr
                for tr in pool
                if (max(tr.confs) if tr.confs else 0.0) >= config.TRACK_HIGH_CONF
            ]

            if cat == "plate":
                anchored_items = self._merge_vehicle_plate_tracks(filtered_pool, dense_vehicles)
            else:
                anchored_items = [(tr, None) for tr in filtered_pool]

            for tr, parent_vid in anchored_items:
                max_conf = max(tr.confs) if tr.confs else 0.0
                if len(tr.observations) < config.TRACK_MIN_HITS:
                    continue
                if cat == "plate":
                    edge = 4.0
                    max_w = max((b[2] - b[0] for b in tr.observations.values()), default=0.0)
                    max_h = max((b[3] - b[1] for b in tr.observations.values()), default=0.0)
                    horiz_clipped = any(
                        b[0] <= edge or b[2] >= self.width - edge
                        for b in tr.observations.values()
                    )
                    vert_clipped = any(
                        b[1] <= edge or b[3] >= self.height - edge
                        for b in tr.observations.values()
                    )
                    req_w = 6.0 if horiz_clipped else float(config.MIN_PLATE_WIDTH)
                    req_h = 4.0 if vert_clipped else float(config.MIN_PLATE_HEIGHT)
                    if max_w < req_w or max_h < req_h:
                        continue

                    if parent_vid is None and dense_vehicles:
                        if max_w < config.UNANCHORED_PLATE_MIN_WIDTH:
                            veh_hits, veh_cov = self._vehicle_coverage(tr, dense_vehicles)
                            if veh_hits < config.TRACK_MIN_HITS or veh_cov < 0.5:
                                continue
                    kept_plate_tracks.append(tr)
                    if max_conf < 0.48 and len(tr.observations) <= 6:
                        review_reasons.append(
                            f"Low-confidence plate track #{tr.track_id} "
                            f"(frames={len(tr.observations)}, max_conf={max_conf:.2f})"
                        )

                if parent_vid is not None and parent_vid in dense_vehicles:
                    dense = self._fill_vehicle_anchored(
                        tr.observations, dense_vehicles[parent_vid], total_frames
                    )
                else:
                    dense = fill_and_extrapolate(
                        tr.observations, self.width, self.height, total_frames
                    )
                dense = smooth_dense_track(dense, self.width, self.height)
                keyframes = simplify_to_keyframes(dense, self.width, self.height)
                if not keyframes:
                    continue

                tracks_out.append(
                    {
                        "id": tr.track_id,
                        "category": cat,
                        "source": "auto",
                        "enabled": True,
                        "blur_style": "gaussian",
                        "pad_x": config.DEFAULT_PAD_X,
                        "pad_y": config.DEFAULT_PAD_Y,
                        "keyframes": keyframes,
                    }
                )

        tracks_out = self._dedupe_overlapping_tracks(tracks_out)

        # Check for persistent large vehicles with no overlapping plate track
        frame_area = float(max(1, self.width * self.height))
        for vt in self._vehicle_tracks:
            if len(vt.observations) <= config.REVIEW_MIN_VEHICLE_FRAMES:
                continue
            avg_area = float(
                np.mean(
                    [
                        max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
                        for b in vt.observations.values()
                    ]
                )
            )
            if avg_area / frame_area < config.REVIEW_MIN_VEHICLE_AREA_RATIO:
                continue

            has_plate = False
            for f_idx, vbox in vt.observations.items():
                for pt in kept_plate_tracks:
                    pbox = pt.observations.get(f_idx)
                    if pbox is None:
                        continue
                    pcx = (pbox[0] + pbox[2]) * 0.5
                    pcy = (pbox[1] + pbox[3]) * 0.5
                    if vbox[0] <= pcx <= vbox[2] and vbox[1] <= pcy <= vbox[3]:
                        has_plate = True
                        break
                if has_plate:
                    break
            if not has_plate:
                review_reasons.append(
                    f"Large vehicle persisted {len(vt.observations)} frames with no plate detected"
                )
                break

        needs_review = len(review_reasons) > 0
        return tracks_out, needs_review, review_reasons

    @staticmethod
    def _box_iou_norm(a: list[float], b: list[float]) -> float:
        xx1, yy1 = max(a[0], b[0]), max(a[1], b[1])
        xx2, yy2 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
        aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
        ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
        union = aa + ab - inter
        return inter / union if union > 0 else 0.0

    def _dedupe_overlapping_tracks(
        self, tracks: list[dict[str, Any]], min_overlap_ratio: float = 0.60, min_iou: float = 0.25
    ) -> list[dict[str, Any]]:
        """Suppress shorter duplicate tracks that overlap a longer track of the same category."""
        if len(tracks) <= 1:
            return tracks

        def _span(tr: dict[str, Any]) -> int:
            kfs = tr["keyframes"]
            return (kfs[-1]["frame"] - kfs[0]["frame"] + 1) if kfs else 0

        ordered = sorted(tracks, key=_span, reverse=True)
        kept: list[dict[str, Any]] = []
        for cand in ordered:
            c_kfs = cand["keyframes"]
            c_f0, c_f1 = c_kfs[0]["frame"], c_kfs[-1]["frame"]
            c_len = max(1, c_f1 - c_f0 + 1)
            is_dup = False
            for base in kept:
                if base["category"] != cand["category"]:
                    continue
                b_kfs = base["keyframes"]
                o0 = max(c_f0, b_kfs[0]["frame"])
                o1 = min(c_f1, b_kfs[-1]["frame"])
                if o1 < o0:
                    continue
                if (o1 - o0 + 1) / c_len < min_overlap_ratio:
                    continue
                step = max(1, (o1 - o0) // 20)
                ious = []
                for f in range(o0, o1 + 1, step):
                    ba = interpolate_box_at_frame(b_kfs, f)
                    ca = interpolate_box_at_frame(c_kfs, f)
                    if ba is not None and ca is not None:
                        ious.append(self._box_iou_norm(ba, ca))
                if ious and float(np.mean(ious)) >= min_iou:
                    is_dup = True
                    break
            if not is_dup:
                kept.append(cand)
        return kept

    def get_vehicle_tracks(self, total_frames: int) -> list[dict[str, Any]]:
        """Export tracked vehicles as normalized keyframe tracks for editor debugging."""
        out: list[dict[str, Any]] = []
        for vt in self._vehicle_tracks:
            if len(vt.observations) < 2:
                continue
            dense = fill_and_extrapolate(
                vt.observations,
                self.width,
                self.height,
                total_frames,
                max_gap=config.VEHICLE_TRACK_MAX_GAP,
                extrapolate_frames=0,
            )
            keyframes = simplify_to_keyframes(dense, self.width, self.height, stride=5)
            if not keyframes:
                continue
            out.append(
                {
                    "id": vt.track_id,
                    "category": "vehicle",
                    "source": "auto",
                    "enabled": False,
                    "blur_style": "none",
                    "pad_x": 0.0,
                    "pad_y": 0.0,
                    "keyframes": keyframes,
                }
            )
        return out
