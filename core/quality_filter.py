"""Quality filtering for raw detections (minimum pixel size & Laplacian sharpness)."""

from __future__ import annotations

import cv2
import numpy as np

import config
from core.detectors.base import Detection


def compute_laplacian_var(frame: np.ndarray, box: list[float]) -> float:
    """Compute Laplacian variance on the grayscale ROI of a raw (unpadded) box."""
    h, w = frame.shape[:2]
    x1 = max(0, int(np.floor(box[0])))
    y1 = max(0, int(np.floor(box[1])))
    x2 = min(w, int(np.ceil(box[2])))
    y2 = min(h, int(np.ceil(box[3])))
    if x2 <= x1 or y2 <= y1:
        return 0.0
    roi = frame[y1:y2, x1:x2]
    if roi.size == 0:
        return 0.0
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def filter_detections(
    frame: np.ndarray,
    detections: list[Detection],
    min_width: int = config.MIN_PLATE_CANDIDATE_WIDTH,
    min_height: int = config.MIN_PLATE_CANDIDATE_HEIGHT,
    max_width_ratio: float = config.MAX_PLATE_WIDTH_RATIO,
    max_height_ratio: float = config.MAX_PLATE_HEIGHT_RATIO,
    min_aspect: float = config.MIN_PLATE_ASPECT,
    max_aspect: float = config.MAX_PLATE_ASPECT,
    min_laplacian_var: float = config.MIN_LAPLACIAN_VAR,
) -> list[Detection]:
    """Filter out tiny, oversized, malformed aspect-ratio, or motion-blurred plate detections.

    Plates clipped by the frame edges are allowed smaller width/height and aspect
    ratios so exiting/entering plates are tracked all the way off-screen.
    """
    h, w = frame.shape[:2]
    max_w = max(120.0, w * max_width_ratio)
    max_h = max(60.0, h * max_height_ratio)
    edge_margin = 4.0
    kept: list[Detection] = []
    for det in detections:
        if det.category == "plate":
            x1, y1, x2, y2 = det.box
            bw = x2 - x1
            bh = y2 - y1
            if bw > max_w or bh > max_h:
                continue
            horiz_clipped = x1 <= edge_margin or x2 >= (w - edge_margin)
            vert_clipped = y1 <= edge_margin or y2 >= (h - edge_margin)
            eff_min_w = min(min_width, 6) if horiz_clipped else min_width
            eff_min_h = min(min_height, 4) if vert_clipped else min_height
            eff_min_aspect = min(min_aspect, 0.25) if horiz_clipped else min_aspect
            eff_max_aspect = max(max_aspect, 12.0) if vert_clipped else max_aspect
            if bw < eff_min_w or bh < eff_min_h:
                continue
            aspect = bw / max(1e-6, bh)
            if aspect < eff_min_aspect or aspect > eff_max_aspect:
                continue
            if compute_laplacian_var(frame, det.box) < min_laplacian_var:
                continue
        kept.append(det)

    # Suppress sub-threshold (< 18x6) fragments when a full-size (>= 18x6) plate already covers them
    if len(kept) > 1:
        full_plates = [
            (i, d)
            for i, d in enumerate(kept)
            if d.category == "plate"
            and (d.box[2] - d.box[0]) >= config.MIN_PLATE_WIDTH
            and (d.box[3] - d.box[1]) >= config.MIN_PLATE_HEIGHT
        ]
        if full_plates:
            drop_indices: set[int] = set()
            boost_conf: dict[int, float] = {}
            for i, d in enumerate(kept):
                if d.category != "plate":
                    continue
                bw = d.box[2] - d.box[0]
                bh = d.box[3] - d.box[1]
                if bw >= config.MIN_PLATE_WIDTH and bh >= config.MIN_PLATE_HEIGHT:
                    continue
                cx = (d.box[0] + d.box[2]) * 0.5
                cy = (d.box[1] + d.box[3]) * 0.5
                for fi, fd in full_plates:
                    if fd.box[0] <= cx <= fd.box[2] and fd.box[1] - 4.0 <= cy <= fd.box[3] + 4.0:
                        drop_indices.add(i)
                        if d.conf > boost_conf.get(fi, fd.conf):
                            boost_conf[fi] = d.conf
                        break
            if drop_indices:
                kept = [
                    Detection(d.category, d.box, boost_conf[i], d.source) if i in boost_conf else d
                    for i, d in enumerate(kept)
                    if i not in drop_indices
                ]

    return kept
