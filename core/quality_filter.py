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
    min_width: int = config.MIN_PLATE_WIDTH,
    min_height: int = config.MIN_PLATE_HEIGHT,
    min_aspect: float = config.MIN_PLATE_ASPECT,
    max_aspect: float = config.MAX_PLATE_ASPECT,
    min_laplacian_var: float = config.MIN_LAPLACIAN_VAR,
) -> list[Detection]:
    """Filter out tiny, malformed aspect-ratio, or motion-blurred plate detections."""
    kept: list[Detection] = []
    for det in detections:
        if det.category == "plate":
            bw = det.box[2] - det.box[0]
            bh = det.box[3] - det.box[1]
            if bw < min_width or bh < min_height:
                continue
            aspect = bw / max(1e-6, bh)
            if aspect < min_aspect or aspect > max_aspect:
                continue
            if compute_laplacian_var(frame, det.box) < min_laplacian_var:
                continue
        kept.append(det)
    return kept
