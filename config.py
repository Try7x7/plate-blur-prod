"""Global configuration for plate-blur-prod."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
MODELS_DIR = Path(os.environ.get("PLATE_MODELS_DIR", str(ROOT_DIR / "models")))
BIN_DIR = Path(os.environ.get("PLATE_BIN_DIR", str(ROOT_DIR / "bin")))
WORKSPACE_DIR = Path(os.environ.get("PLATE_WORKSPACE_DIR", str(ROOT_DIR / "workspace")))

# Model paths & fixed input sizes
YOLO_VEHICLE_MODEL = MODELS_DIR / "yolo11s.onnx"
YOLO_VEHICLE_IMGSZ = 640
VEHICLE_CLASS_IDS = frozenset({2, 3, 5, 7})  # COCO: car, motorcycle, bus, truck
VEHICLE_CONF_THRES = 0.35

_PLATE_V1L = MODELS_DIR / "plate_v1l.onnx"
_PLATE_V1M = MODELS_DIR / "plate_v1m.onnx"
PLATE_MODEL = _PLATE_V1L if _PLATE_V1L.is_file() else _PLATE_V1M
PLATE_IMGSZ = 640 if PLATE_MODEL == _PLATE_V1L else 960
PLATE_CONF_THRES = 0.25  # Entry threshold for ByteTrack
PLATE_IOU_THRES = 0.45

# High-precision detection pipeline (crop-only by default; full-frame & flip TTA optional)
HIGH_PRECISION_MODE = True
ENABLE_FULL_FRAME = False
ENABLE_FLIP_TTA = False
VEHICLE_CROP_PAD = 0.08
VEHICLE_MAX_PLATE_AREA_RATIO = 0.20
VEHICLE_MIN_PLATE_REL_Y = 0.20

# Quality filter (evaluated on raw unpadded box)
# Hysteresis: single-frame candidates enter tracker at (14x4), confirmed tracks must peak >= (18x6)
MIN_PLATE_WIDTH = 18
MIN_PLATE_HEIGHT = 6
MIN_PLATE_CANDIDATE_WIDTH = 14
MIN_PLATE_CANDIDATE_HEIGHT = 4
MAX_PLATE_WIDTH_RATIO = 0.22
MAX_PLATE_HEIGHT_RATIO = 0.08
MIN_PLATE_ASPECT = 0.85
MAX_PLATE_ASPECT = 7.0
MIN_LAPLACIAN_VAR = 60.0

# Default blur padding ratios (relative to box width/height)
DEFAULT_PAD_X = 0.20
DEFAULT_PAD_Y = 0.28

# Tracker & keyframe simplification
TRACK_HIGH_CONF = 0.38
TRACK_LOW_CONF = 0.25
TRACK_MIN_HITS = 4
TRACK_MAX_GAP = 15
TRACK_EXTRAPOLATE_FRAMES = 4
KEYFRAME_STRIDE = 5

# Vehicle-anchored plate tracking (bridges long plate flickers on stable vehicles)
VEHICLE_TRACK_MAX_GAP = 10
VEHICLE_ANCHOR_MAX_GAP = 60
VEHICLE_ANCHOR_EXTEND_FRAMES = (
    0  # 0 = extend across full vehicle lifespan (guarded by aspect ratio)
)
UNANCHORED_PLATE_MIN_WIDTH = 80.0

# Camera Motion Compensation (BoT-SORT sparse optical flow)
ENABLE_CMC = True
CMC_SCALE = 0.25

# Quality review heuristics
REVIEW_MIN_VEHICLE_FRAMES = 15
REVIEW_MIN_VEHICLE_AREA_RATIO = 0.02

# Video encoding settings
VIDEO_CODEC = os.environ.get("PLATE_VIDEO_CODEC", "libx264")
VIDEO_PRESET = os.environ.get("PLATE_VIDEO_PRESET", "medium")
VIDEO_CRF = int(os.environ.get("PLATE_VIDEO_CRF", "20"))
AUDIO_CODEC = "aac"
AUDIO_BITRATE = "128k"

# CPU execution threads (defaults to 8 P-cores to avoid hybrid-core contention)
CPU_THREADS = int(os.environ.get("PLATE_THREADS", "8"))


def resolve_binary(name: str) -> str:
    """Resolve an external binary (ffmpeg/ffprobe) from bin/ first, then PATH."""
    exe = f"{name}.exe" if sys.platform == "win32" else name
    candidate = BIN_DIR / exe
    if candidate.is_file():
        return str(candidate)
    return name
