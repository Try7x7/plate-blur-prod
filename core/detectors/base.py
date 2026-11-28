"""Base detector interface and Detection dataclass."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Detection:
    """Single-frame object detection in pixel xyxy coordinates."""

    category: str
    box: list[float]  # [x1, y1, x2, y2] in pixels
    conf: float
    source: str = ""


class BaseDetector(ABC):
    """Abstract base class for target-specific detectors."""

    category: str = ""

    @abstractmethod
    def detect(self, frame: np.ndarray, context: dict[str, Any]) -> list[Detection]:
        """Run detection on a BGR uint8 frame and return pixel-space Detections."""
