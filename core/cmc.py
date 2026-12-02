"""Sparse optical-flow Camera Motion Compensation (BoT-SORT style CMC)."""

from __future__ import annotations

import cv2
import numpy as np

IDENTITY_AFFINE = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)


def warp_box(box: list[float], affine: np.ndarray) -> list[float]:
    """Warp an xyxy box via center affine transform + isotropic scale (avoids AABB roll bloat)."""
    x1, y1, x2, y2 = box
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5
    bw = max(0.0, x2 - x1)
    bh = max(0.0, y2 - y1)

    m = affine.astype(np.float64)
    ncx = m[0, 0] * cx + m[0, 1] * cy + m[0, 2]
    ncy = m[1, 0] * cx + m[1, 1] * cy + m[1, 2]
    det = m[0, 0] * m[1, 1] - m[0, 1] * m[1, 0]
    scale = float(np.sqrt(max(0.0, abs(det))))
    nbw = bw * scale
    nbh = bh * scale
    return [
        float(ncx - nbw * 0.5),
        float(ncy - nbh * 0.5),
        float(ncx + nbw * 0.5),
        float(ncy + nbh * 0.5),
    ]


def warp_velocity(vx: float, vy: float, affine: np.ndarray) -> tuple[float, float]:
    """Transform a 2D velocity vector by the linear 2x2 part of an affine matrix."""
    m = affine.astype(np.float64)
    nvx = float(m[0, 0] * vx + m[0, 1] * vy)
    nvy = float(m[1, 0] * vx + m[1, 1] * vy)
    return nvx, nvy


class CameraMotionEstimator:
    """Estimate frame-to-frame 2D affine camera motion on background features."""

    def __init__(self, scale: float = 0.25, max_corners: int = 150) -> None:
        self.scale = scale
        self.max_corners = max_corners
        self._prev_gray: np.ndarray | None = None
        self._prev_exclude_boxes: list[list[float]] | None = None

    def _build_mask(
        self, shape: tuple[int, int], exclude_boxes: list[list[float]] | None
    ) -> np.ndarray | None:
        if not exclude_boxes:
            return None
        h, w = shape
        mask = np.full((h, w), 255, dtype=np.uint8)
        for bx1, by1, bx2, by2 in exclude_boxes:
            x1 = max(0, int(bx1 * self.scale))
            y1 = max(0, int(by1 * self.scale))
            x2 = min(w, int(bx2 * self.scale))
            y2 = min(h, int(by2 * self.scale))
            if x2 > x1 and y2 > y1:
                mask[y1:y2, x1:x2] = 0
        return mask

    def estimate(
        self,
        frame: np.ndarray,
        exclude_boxes: list[list[float]] | None = None,
    ) -> np.ndarray:
        """Estimate 2x3 affine transform from previous frame to current frame."""
        small = cv2.resize(frame, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        if self._prev_gray is None or self._prev_gray.shape != gray.shape:
            self._prev_gray = gray
            self._prev_exclude_boxes = [list(b) for b in exclude_boxes] if exclude_boxes else None
            return IDENTITY_AFFINE.copy()

        # Features are extracted from the previous frame, so mask with previous-frame boxes.
        mask = self._build_mask(self._prev_gray.shape, self._prev_exclude_boxes)
        pts = cv2.goodFeaturesToTrack(
            self._prev_gray,
            maxCorners=self.max_corners,
            qualityLevel=0.01,
            minDistance=10,
            mask=mask,
        )
        affine = IDENTITY_AFFINE.copy()
        if pts is not None and len(pts) >= 6:
            nxt, status, _ = cv2.calcOpticalFlowPyrLK(self._prev_gray, gray, pts, None)
            if nxt is not None and status is not None:
                good = status.ravel() == 1
                if int(np.count_nonzero(good)) >= 6:
                    m, _ = cv2.estimateAffinePartial2D(
                        pts[good], nxt[good], method=cv2.RANSAC, ransacReprojThreshold=3.0
                    )
                    if m is not None and np.all(np.isfinite(m)):
                        m_full = m.astype(np.float32)
                        m_full[0, 2] /= self.scale
                        m_full[1, 2] /= self.scale
                        det_scale = float(np.hypot(m_full[0, 0], m_full[0, 1]))
                        if 0.85 <= det_scale <= 1.15:
                            affine = m_full

        self._prev_gray = gray
        self._prev_exclude_boxes = [list(b) for b in exclude_boxes] if exclude_boxes else None
        return affine
