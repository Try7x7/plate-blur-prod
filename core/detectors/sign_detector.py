"""Placeholder storefront sign/text detector plugin."""

from __future__ import annotations

from typing import Any

import numpy as np

from core.detectors.base import BaseDetector, Detection


class SignDetector(BaseDetector):
    """Placeholder detector for signs/text (returns empty list until model is configured)."""

    category = "sign"

    def detect(self, frame: np.ndarray, context: dict[str, Any]) -> list[Detection]:
        return []
