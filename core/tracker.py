"""Pure NumPy + SciPy lightweight ByteTrack, interpolation, and keyframe simplification."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

import config
from core.detectors.base import Detection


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
    return np.where(union > 0, inter / union, 0.0)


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

    def add(self, frame_idx: int, box: list[float], conf: float) -> None:
        if self.observations:
            prev_frame = max(self.observations)
            dt = max(1, frame_idx - prev_frame)
            prev_box = self.observations[prev_frame]
            pcx = (prev_box[0] + prev_box[2]) * 0.5
            pcy = (prev_box[1] + prev_box[3]) * 0.5
            ncx = (box[0] + box[2]) * 0.5
            ncy = (box[1] + box[3]) * 0.5
            inst_vx = (ncx - pcx) / dt
            inst_vy = (ncy - pcy) / dt
            self.vx = 0.6 * inst_vx + 0.4 * self.vx
            self.vy = 0.6 * inst_vy + 0.4 * self.vy
        self.observations[frame_idx] = list(box)
        self.confs.append(conf)
        self.last_frame = frame_idx

    def predict(self, frame_idx: int) -> list[float]:
        dt = max(0, frame_idx - self.last_frame)
        b = self.observations[self.last_frame]
        dx = self.vx * dt
        dy = self.vy * dt
        return [b[0] + dx, b[1] + dy, b[2] + dx, b[3] + dy]


def _associate(
    tracks: list[_ActiveTrack],
    dets: list[Detection],
    frame_idx: int,
    iou_thres: float = 0.20,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    if not tracks or not dets:
        return [], list(range(len(tracks))), list(range(len(dets)))

    t_boxes = np.array([t.predict(frame_idx) for t in tracks], dtype=np.float32)
    d_boxes = np.array([d.box for d in dets], dtype=np.float32)
    ious = _iou_matrix(t_boxes, d_boxes)
    dists = _center_dist_matrix(t_boxes, d_boxes)
    t_widths = np.maximum(16.0, t_boxes[:, 2] - t_boxes[:, 0])

    # Combined cost: prefer IoU, allow normalized center distance for fast-moving small boxes
    cost = 1.0 - ious
    row_ind, col_ind = linear_sum_assignment(cost)

    matched: list[tuple[int, int]] = []
    unmatched_t = set(range(len(tracks)))
    unmatched_d = set(range(len(dets)))

    for r, c in zip(row_ind, col_ind, strict=True):
        if ious[r, c] >= iou_thres or dists[r, c] <= t_widths[r] * 1.2:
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

    # Velocity-based head/tail extrapolation
    if extrapolate_frames > 0 and len(frames) >= 2:
        # Head velocity from first up to 4 frames
        head_f = frames[: min(4, len(frames))]
        dt_h = max(1, head_f[-1] - head_f[0])
        b_h0 = np.array(observations[head_f[0]], dtype=np.float32)
        b_h1 = np.array(observations[head_f[-1]], dtype=np.float32)
        v_head = ((b_h1 - b_h0) / dt_h).tolist()
        for step in range(1, extrapolate_frames + 1):
            f = frames[0] - step
            if f < 0:
                break
            box = [observations[frames[0]][i] - v_head[i] * step for i in range(4)]
            dense[f] = _clamp_pixel_box(box, width, height)

        # Tail velocity from last up to 4 frames
        tail_f = frames[-min(4, len(frames)) :]
        dt_t = max(1, tail_f[-1] - tail_f[0])
        b_t0 = np.array(observations[tail_f[0]], dtype=np.float32)
        b_t1 = np.array(observations[tail_f[-1]], dtype=np.float32)
        v_tail = ((b_t1 - b_t0) / dt_t).tolist()
        for step in range(1, extrapolate_frames + 1):
            f = frames[-1] + step
            if total_frames > 0 and f >= total_frames:
                break
            box = [observations[frames[-1]][i] + v_tail[i] * step for i in range(4)]
            dense[f] = _clamp_pixel_box(box, width, height)

    return dense


def simplify_to_keyframes(
    dense: dict[int, list[float]],
    width: int,
    height: int,
    stride: int = config.KEYFRAME_STRIDE,
    turn_tol_px: float = 4.0,
) -> list[dict[str, Any]]:
    """Downsample dense frame boxes to normalized keyframes using stride + turning points."""
    frames = sorted(dense)
    if not frames:
        return []

    kept_frames: list[int] = [frames[0]]
    for i in range(1, len(frames) - 1):
        f_prev = kept_frames[-1]
        f_curr = frames[i]
        f_next = frames[i + 1]

        # Break across large un-interpolated gaps
        if f_curr - frames[i - 1] > 1 or f_next - f_curr > 1:
            kept_frames.append(f_curr)
            continue

        if f_curr - f_prev >= stride:
            kept_frames.append(f_curr)
            continue

        # Check deviation from linear segment [f_prev -> f_next]
        b_prev = np.array(dense[f_prev], dtype=np.float32)
        b_next = np.array(dense[f_next], dtype=np.float32)
        b_curr = np.array(dense[f_curr], dtype=np.float32)
        alpha = (f_curr - f_prev) / max(1, f_next - f_prev)
        interp = (1.0 - alpha) * b_prev + alpha * b_next
        if float(np.max(np.abs(b_curr - interp))) > turn_tol_px:
            kept_frames.append(f_curr)

    if frames[-1] != kept_frames[-1]:
        kept_frames.append(frames[-1])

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
    for i, kf in enumerate(keyframes):
        if kf["frame"] == frame_idx:
            return list(kf["box"])
        if kf["frame"] > frame_idx:
            prev = keyframes[i - 1]
            gap = kf["frame"] - prev["frame"]
            if max_gap is not None and gap > max_gap:
                return None
            alpha = (frame_idx - prev["frame"]) / gap
            return [(1.0 - alpha) * prev["box"][j] + alpha * kf["box"][j] for j in range(4)]
    return None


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
    ) -> None:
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

        # Track vehicles for needs_review diagnostics
        if vehicles:
            v_dets = [Detection(category="vehicle", box=v, conf=1.0) for v in vehicles]
            v_active = [t for t in self._vehicle_tracks if frame_idx - t.last_frame <= 5]
            matched_v, _, unm_v = _associate(v_active, v_dets, frame_idx, iou_thres=0.3)
            for ti, di in matched_v:
                v_active[ti].add(frame_idx, v_dets[di].box, 1.0)
            for di in unm_v:
                vt = _ActiveTrack(track_id=len(self._vehicle_tracks) + 1, category="vehicle")
                vt.add(frame_idx, v_dets[di].box, 1.0)
                self._vehicle_tracks.append(vt)

    def finalize(self, total_frames: int) -> tuple[list[dict[str, Any]], bool, list[str]]:
        """Filter short/low-conf tracks, interpolate/extrapolate, simplify, and flag review."""
        tracks_out: list[dict[str, Any]] = []
        review_reasons: list[str] = []
        kept_plate_tracks: list[_ActiveTrack] = []

        for cat, pool in self._tracks_by_cat.items():
            for tr in pool:
                max_conf = max(tr.confs) if tr.confs else 0.0
                if (
                    len(tr.observations) <= config.TRACK_MIN_HITS_IF_LOW_CONF
                    and max_conf < config.TRACK_HIGH_CONF
                ):
                    continue

                if cat == "plate":
                    kept_plate_tracks.append(tr)
                    if max_conf < 0.30 and len(tr.observations) <= 4:
                        review_reasons.append(
                            f"Low-confidence plate track #{tr.track_id} "
                            f"(frames={len(tr.observations)}, max_conf={max_conf:.2f})"
                        )

                dense = fill_and_extrapolate(tr.observations, self.width, self.height, total_frames)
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
                max_gap=5,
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
