"""Placeholder face detector plugin."""

from __future__ import annotations

from typing import Any

import numpy as np

from core.detectors.base import BaseDetector, Detection


class FaceDetector(BaseDetector):
    """Placeholder detector for faces (returns empty list until model is configured)."""

    category = "face"

    def detect(self, frame: np.ndarray, context: dict[str, Any]) -> list[Detection]:
        return []
