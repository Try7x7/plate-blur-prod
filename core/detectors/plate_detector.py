"""License plate detector with vehicle-crop zoom-in and optional horizontal-flip TTA."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

import config
from core.detectors.base import BaseDetector, Detection
from core.ep import create_session


def letterbox(img: np.ndarray, new_shape: int) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Resize and pad image to square new_shape x new_shape."""
    h, w = img.shape[:2]
    scale = min(new_shape / h, new_shape / w)
    new_unpad = (int(round(w * scale)), int(round(h * scale)))
    dw = (new_shape - new_unpad[0]) / 2.0
    dh = (new_shape - new_unpad[1]) / 2.0

    if (w, h) != new_unpad:
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)

    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(
        img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    return padded, scale, (dw, dh)


def preprocess(img: np.ndarray, imgsz: int) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Convert BGR uint8 image to NCHW float32 [0, 1] tensor."""
    padded, scale, pad = letterbox(img, imgsz)
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    chw = np.transpose(rgb, (2, 0, 1))
    blob = np.ascontiguousarray(chw[None, ...], dtype=np.float32) / 255.0
    return blob, scale, pad


def nms_boxes(boxes: np.ndarray, scores: np.ndarray, iou_thres: float) -> list[int]:
    """Pure NumPy greedy NMS on xyxy boxes."""
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[order[1:]] - inter
        iou = np.where(union > 0, inter / union, 0.0)
        order = order[np.where(iou <= iou_thres)[0] + 1]
    return keep


def fuse_or_nms_boxes(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_thres: float,
    containment_thres: float = 0.70,
) -> list[tuple[list[float], float, int]]:
    """Combine WBF (confidence-weighted average) for overlapping boxes with half-plate fusion."""
    if len(boxes) == 0:
        return []
    order = scores.argsort()[::-1].tolist()
    used = [False] * len(boxes)
    results: list[tuple[list[float], float, int]] = []

    for i in order:
        if used[i]:
            continue
        used[i] = True
        cur = boxes[i].astype(np.float64).copy()
        w_sum = float(scores[i])
        acc = cur * w_sum
        best_score = float(scores[i])

        for j in order:
            if used[j]:
                continue
            b = boxes[j].astype(np.float64)
            xx1 = max(cur[0], b[0])
            yy1 = max(cur[1], b[1])
            xx2 = min(cur[2], b[2])
            yy2 = min(cur[3], b[3])
            inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
            if inter <= 0.0:
                continue
            area_cur = max(1e-6, (cur[2] - cur[0]) * (cur[3] - cur[1]))
            area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
            iou = inter / (area_cur + area_b - inter)
            cur_in_b = inter / area_cur
            b_in_cur = inter / area_b

            if (
                cur_in_b >= containment_thres
                and area_b > area_cur * 1.30
                and (b[2] - b[0]) >= config.MIN_PLATE_WIDTH
                and (b[3] - b[1]) >= config.MIN_PLATE_HEIGHT
            ):
                used[j] = True
                union = np.array(
                    [min(cur[0], b[0]), min(cur[1], b[1]), max(cur[2], b[2]), max(cur[3], b[3])]
                )
                uw = max(1.0, union[2] - union[0])
                uh = max(1.0, union[3] - union[1])
                if config.MIN_PLATE_ASPECT <= (uw / uh) <= config.MAX_PLATE_ASPECT:
                    cur = union
                    acc = cur * w_sum
            elif iou >= iou_thres:
                used[j] = True
                # Weighted Boxes Fusion: average coordinates weighted by confidence
                w = float(scores[j])
                acc += b * w
                w_sum += w
                cur = acc / w_sum
            elif b_in_cur >= containment_thres:
                # Suppress smaller sliver without distorting cur
                used[j] = True

        results.append((cur.tolist(), best_score, i))
    return results


def merge_colinear_vehicle_fragments(
    fused: list[tuple[list[float], float, int]],
    vehicles: list[list[float]],
) -> list[tuple[list[float], float, int]]:
    """Merge horizontally split fragments of the same occluded plate (e.g. behind a tree/pole)."""
    if len(fused) < 2 or not vehicles:
        return fused

    def _best_vehicle_idx(box: list[float]) -> int | None:
        pcx = (box[0] + box[2]) * 0.5
        pcy = (box[1] + box[3]) * 0.5
        best_idx: int | None = None
        best_area = float("inf")
        for idx, v in enumerate(vehicles):
            if v[0] <= pcx <= v[2] and v[1] <= pcy <= v[3]:
                va = max(1.0, (v[2] - v[0]) * (v[3] - v[1]))
                if va < best_area:
                    best_area = va
                    best_idx = idx
        return best_idx

    v_assign = [_best_vehicle_idx(bx) for bx, _, _ in fused]
    used = [False] * len(fused)
    out: list[tuple[list[float], float, int]] = []

    for i in range(len(fused)):
        if used[i]:
            continue
        bx_i, sc_i, orig_i = fused[i]
        vid_i = v_assign[i]
        if vid_i is None:
            used[i] = True
            out.append(fused[i])
            continue

        vbox = vehicles[vid_i]
        vw = max(1.0, vbox[2] - vbox[0])
        cur = list(bx_i)
        best_sc = sc_i
        best_orig = orig_i
        used[i] = True

        for j in range(i + 1, len(fused)):
            if used[j] or v_assign[j] != vid_i:
                continue
            bx_j, sc_j, orig_j = fused[j]
            wi, hi = max(1.0, cur[2] - cur[0]), max(1.0, cur[3] - cur[1])
            wj, hj = max(1.0, bx_j[2] - bx_j[0]), max(1.0, bx_j[3] - bx_j[1])
            # Only merge partial fragments, never two full plates
            if wi >= 0.28 * vw or wj >= 0.28 * vw:
                continue
            cy_i = (cur[1] + cur[3]) * 0.5
            cy_j = (bx_j[1] + bx_j[3]) * 0.5
            max_h = max(hi, hj)
            min_h = max(1.0, min(hi, hj))
            if abs(cy_i - cy_j) > 0.45 * max_h or (max_h / min_h) > 1.6:
                continue
            horiz_gap = max(cur[0], bx_j[0]) - min(cur[2], bx_j[2])
            if horiz_gap < -4.0 or horiz_gap > 2.2 * max_h:
                continue
            union = [
                min(cur[0], bx_j[0]),
                min(cur[1], bx_j[1]),
                max(cur[2], bx_j[2]),
                max(cur[3], bx_j[3]),
            ]
            uw = max(1.0, union[2] - union[0])
            uh = max(1.0, union[3] - union[1])
            if uw <= 0.42 * vw and 2.0 <= (uw / uh) <= 6.2:
                used[j] = True
                cur = union
                if sc_j > best_sc:
                    best_sc = sc_j
                    best_orig = orig_j

        out.append((cur, best_sc, best_orig))

    return out


def decode_yolo(
    raw_output: np.ndarray,
    orig_shape: tuple[int, int],
    scale: float,
    pad: tuple[float, float],
    conf_thres: float,
    iou_thres: float,
    allowed_classes: frozenset[int] | None = None,
    class_agnostic: bool = False,
) -> list[tuple[int, float, list[float]]]:
    """Decode YOLO [1, 4+C, N] output into (cls_id, conf, [x1, y1, x2, y2])."""
    preds = raw_output[0]
    if preds.shape[0] < preds.shape[1]:
        preds = preds.T  # [N, 4+C]

    class_scores = preds[:, 4:]
    cls_ids = np.argmax(class_scores, axis=1)
    confs = class_scores[np.arange(len(preds)), cls_ids]

    mask = confs >= conf_thres
    if allowed_classes is not None:
        mask &= np.isin(cls_ids, list(allowed_classes))
    if not np.any(mask):
        return []

    boxes_xywh = preds[mask, :4]
    confs = confs[mask]
    cls_ids = cls_ids[mask]

    cx, cy, w, h = boxes_xywh[:, 0], boxes_xywh[:, 1], boxes_xywh[:, 2], boxes_xywh[:, 3]
    boxes_xyxy = np.stack([cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0], axis=1)

    if class_agnostic:
        keep = nms_boxes(boxes_xyxy, confs, iou_thres)
    else:
        max_wh = 7680.0
        offsets = cls_ids.astype(np.float32)[:, None] * max_wh
        keep = nms_boxes(boxes_xyxy + offsets, confs, iou_thres)

    orig_h, orig_w = orig_shape
    dw, dh = pad
    out: list[tuple[int, float, list[float]]] = []
    for idx in keep:
        bx1 = float(np.clip((boxes_xyxy[idx, 0] - dw) / scale, 0.0, orig_w))
        by1 = float(np.clip((boxes_xyxy[idx, 1] - dh) / scale, 0.0, orig_h))
        bx2 = float(np.clip((boxes_xyxy[idx, 2] - dw) / scale, 0.0, orig_w))
        by2 = float(np.clip((boxes_xyxy[idx, 3] - dh) / scale, 0.0, orig_h))
        if bx2 > bx1 and by2 > by1:
            out.append((int(cls_ids[idx]), float(confs[idx]), [bx1, by1, bx2, by2]))
    return out


class PlateDetector(BaseDetector):
    """License plate detector combining full-frame, vehicle-crop zoom-in, and flip TTA."""

    category = "plate"

    def __init__(
        self,
        plate_model: Path = config.PLATE_MODEL,
        vehicle_model: Path = config.YOLO_VEHICLE_MODEL,
        high_precision: bool = config.HIGH_PRECISION_MODE,
        full_frame: bool = config.ENABLE_FULL_FRAME,
        flip_tta: bool = config.ENABLE_FLIP_TTA,
        plate_conf: float = config.PLATE_CONF_THRES,
        plate_iou: float = config.PLATE_IOU_THRES,
    ) -> None:
        self.high_precision = high_precision
        # Always run full-frame if vehicle-crop mode is disabled
        self.full_frame = full_frame or (not high_precision)
        self.flip_tta = flip_tta
        self.plate_conf = plate_conf
        self.plate_iou = plate_iou

        self.plate_sess: Any = create_session(plate_model, input_size=config.PLATE_IMGSZ)
        self.plate_in = self.plate_sess.get_inputs()[0].name
        self.vehicle_sess: Any | None = (
            create_session(vehicle_model, input_size=config.YOLO_VEHICLE_IMGSZ)
            if high_precision
            else None
        )
        self.vehicle_in = (
            self.vehicle_sess.get_inputs()[0].name if self.vehicle_sess is not None else ""
        )

    def _run_plate(self, img: np.ndarray) -> list[tuple[float, list[float]]]:
        blob, scale, pad = preprocess(img, config.PLATE_IMGSZ)
        raw = self.plate_sess.run(None, {self.plate_in: blob})[0]
        decoded = decode_yolo(
            raw, img.shape[:2], scale, pad, conf_thres=self.plate_conf, iou_thres=self.plate_iou
        )
        return [(conf, box) for _, conf, box in decoded]

    def _detect_vehicles(self, frame: np.ndarray) -> list[list[float]]:
        if self.vehicle_sess is None:
            return []
        blob, scale, pad = preprocess(frame, config.YOLO_VEHICLE_IMGSZ)
        raw = self.vehicle_sess.run(None, {self.vehicle_in: blob})[0]
        decoded = decode_yolo(
            raw,
            frame.shape[:2],
            scale,
            pad,
            conf_thres=config.VEHICLE_CONF_THRES,
            iou_thres=0.45,
            allowed_classes=config.VEHICLE_CLASS_IDS,
            class_agnostic=True,
        )
        return [box for _, _, box in decoded]

    def detect(self, frame: np.ndarray, context: dict[str, Any]) -> list[Detection]:
        h, w = frame.shape[:2]
        candidates: list[tuple[float, list[float], str]] = []

        # 1. Vehicle detection + zoomed crop pass
        if self.high_precision and self.vehicle_sess is not None:
            vehicles = self._detect_vehicles(frame)
            context["vehicles"] = vehicles
            for vx1, vy1, vx2, vy2 in vehicles:
                vw, vh = vx2 - vx1, vy2 - vy1
                pad_x = vw * config.VEHICLE_CROP_PAD
                pad_y = vh * config.VEHICLE_CROP_PAD
                cx1 = max(0, int(np.floor(vx1 - pad_x)))
                cy1 = max(0, int(np.floor(vy1 - pad_y)))
                cx2 = min(w, int(np.ceil(vx2 + pad_x)))
                cy2 = min(h, int(np.ceil(vy2 + pad_y)))
                if cx2 - cx1 < 16 or cy2 - cy1 < 16:
                    continue
                crop = frame[cy1:cy2, cx1:cx2]
                crop_area = float((cx2 - cx1) * (cy2 - cy1))
                for conf, box in self._run_plate(crop):
                    box_area = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
                    if box_area > crop_area * config.VEHICLE_MAX_PLATE_AREA_RATIO:
                        continue
                    candidates.append(
                        (conf, [box[0] + cx1, box[1] + cy1, box[2] + cx1, box[3] + cy1], "crop")
                    )

        # 2. Optional full-frame pass (disabled by default when vehicle-crop mode is active)
        if self.full_frame or self.vehicle_sess is None:
            for conf, box in self._run_plate(frame):
                candidates.append((conf, box, "full"))

        # 3. Optional horizontal flip TTA on full frame
        # Keep flip detections only when inside a detected vehicle or corroborated by crop/full
        if self.flip_tta:
            pos_boxes = [b for _, b, _ in candidates]
            vehs = context.get("vehicles") or []
            flipped = cv2.flip(frame, 1)
            for conf, box in self._run_plate(flipped):
                fbox = [w - box[2], box[1], w - box[0], box[3]]
                if self._is_corroborated_flip(fbox, vehs, pos_boxes):
                    candidates.append((conf, fbox, "flip"))

        if not candidates:
            context["raw_plates"] = []
            return []

        context["raw_plates"] = [
            {"box": b, "conf": round(c, 4), "source": s} for c, b, s in candidates
        ]

        boxes_arr = np.array([b for _, b, _ in candidates], dtype=np.float32)
        scores_arr = np.array([c for c, _, _ in candidates], dtype=np.float32)
        fused = fuse_or_nms_boxes(boxes_arr, scores_arr, self.plate_iou)

        # Filter detections against detected vehicles (reject oversized or roof false positives)
        vehicles = context.get("vehicles") or []
        if vehicles:
            fused = merge_colinear_vehicle_fragments(fused, vehicles)
        results: list[Detection] = []
        for bx, sc, orig_idx in fused:
            if vehicles and self._is_invalid_in_vehicle(bx, vehicles):
                continue
            results.append(
                Detection(
                    category=self.category,
                    box=bx,
                    conf=sc,
                    source=candidates[orig_idx][2],
                )
            )
        return results

    @staticmethod
    def _is_corroborated_flip(
        fbox: list[float],
        vehicles: list[list[float]],
        pos_boxes: list[list[float]],
        min_iou: float = 0.20,
    ) -> bool:
        """Accept flip-TTA box only if inside a vehicle box or overlapping a crop/full box."""
        cx = (fbox[0] + fbox[2]) * 0.5
        cy = (fbox[1] + fbox[3]) * 0.5
        for v in vehicles:
            if v[0] <= cx <= v[2] and v[1] <= cy <= v[3]:
                return True
        fa = max(1e-6, (fbox[2] - fbox[0]) * (fbox[3] - fbox[1]))
        for pb in pos_boxes:
            xx1 = max(fbox[0], pb[0])
            yy1 = max(fbox[1], pb[1])
            xx2 = min(fbox[2], pb[2])
            yy2 = min(fbox[3], pb[3])
            inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
            if inter <= 0.0:
                continue
            pa = max(1e-6, (pb[2] - pb[0]) * (pb[3] - pb[1]))
            if inter / (fa + pa - inter) >= min_iou:
                return True
        return False

    @staticmethod
    def _is_invalid_in_vehicle(box: list[float], vehicles: list[list[float]]) -> bool:
        """Reject plate boxes that cover >20% of their containing vehicle or sit on the roof."""
        pcx = (box[0] + box[2]) * 0.5
        pcy = (box[1] + box[3]) * 0.5
        p_area = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])

        best_v: list[float] | None = None
        best_area = float("inf")
        for v in vehicles:
            if v[0] <= pcx <= v[2] and v[1] <= pcy <= v[3]:
                va = max(1.0, (v[2] - v[0]) * (v[3] - v[1]))
                if va < best_area:
                    best_area = va
                    best_v = v

        if best_v is None:
            return False
        if p_area / best_area > config.VEHICLE_MAX_PLATE_AREA_RATIO:
            return True
        vh = max(1.0, best_v[3] - best_v[1])
        rel_y = (pcy - best_v[1]) / vh
        return rel_y < config.VEHICLE_MIN_PLATE_REL_Y
