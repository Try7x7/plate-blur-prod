# plate-blur-prod

Lightweight, cross-platform multi-target video blurring pipeline (`plate`, and extensible `face` / `sign` detectors) powered by ONNX Runtime / OpenVINO — **without `torch`, `ultralytics`, or C++-compiled `lap`**.

> Detailed algorithm & module design notes: see [docs/IMPLEMENTATION.md](docs/IMPLEMENTATION.md).

## Key Features

- **Decoupled Two-Pass Pipeline**:
  - **Pass 1 (`python -m core.pass1_detect`)**: Constant-FPS decoding via `ffmpeg`, vehicle + zoomed-crop plate detection (with optional `--full-frame` & `--flip-tta`), WBF/fragment box fusion, hysteresis quality filtering, BoT-SORT sparse optical-flow CMC, pure NumPy+SciPy ByteTrack with vehicle-anchored bridging, zero-phase log-space smoothing, 4D RDP keyframe simplification, and atomic `tracks.json` (v2) + `raw_detections.json` output.
  - **Pass 2 (`python -m core.pass2_render`)**: Zero ML/ONNX imports — reads `tracks.json`, interpolates boxes per frame, applies Gaussian or pixelate blur with configurable padding, and atomically encodes MP4 with blur metadata tags.
- **Web Keyframe Editor (`web/server.py`)**: FastAPI backend + `<video>` / `<canvas>` editor with frame-exact `/frame?idx=N` stepping, raw detection & vehicle debug overlays, disk-persisted serial job queue, and Windows sleep/wake watchdog.
- **Single Codebase, Mutually Exclusive Hardware Builds**:
  - `openvino` — Native [Intel OpenVINO](https://www.intel.com/content/www/us/en/developer/tools/openvino-toolkit/download.html) (`openvino`, auto-selects `NPU` → `GPU` → `CPU` with compiled blob cache)
  - `cpu` — Linux VPS / pure CPU (`onnxruntime`)
  - `cuda` — NVIDIA GPU (`onnxruntime-gpu`)

## Project Structure

```text
plate-blur-prod/
├── config.py                  # Central hyperparameters, paths & env var overrides
├── core/
│   ├── detectors/             # PlateDetector (vehicle crop + TTA + WBF), Face/Sign stubs
│   ├── cmc.py                 # BoT-SORT sparse optical-flow Camera Motion Compensation
│   ├── ep.py                  # ONNX Runtime & Native OpenVINO session factory
│   ├── pass1_detect.py        # Pass 1 CLI (detect + filter + track -> tracks.json)
│   ├── pass2_render.py        # Pass 2 CLI (tracks.json -> blurred MP4, no ML imports)
│   ├── power.py               # Sleep prevention during long jobs
│   ├── quality_filter.py      # Hysteresis size gate, aspect, Laplacian sharpness & fragment suppression
│   ├── smoothing.py           # Time-aware Hampel outlier rejection & zero-phase log-size smoothing
│   ├── tracker.py             # ByteTrack, vehicle anchoring, coverage guard & 4D RDP simplification
│   ├── tracks_io.py           # tracks.json v2 schema, atomic I/O & manual-edit preservation
│   └── video_io.py            # FFmpeg/FFprobe wrappers, rotation handling & metadata tags
├── web/
│   ├── server.py              # FastAPI server & serial subprocess JobManager
│   ├── watchdog.py            # Sleep/wake watchdog (exit 88 auto-restart)
│   └── static/                # Web UI & frame-accurate keyframe editor
├── docs/
│   └── IMPLEMENTATION.md      # Detailed algorithm & engineering implementation notes
├── tests/                     # Unit & regression tests (pytest)
├── models/                    # ONNX models (yolo11s.onnx, plate_v1l.onnx / plate_v1m.onnx)
└── workspace/                 # inputs/, tracks/, outputs/, queue.json
```

## Setup

Requires Python 3.11, [`uv`](https://docs.astral.sh/uv/), and `ffmpeg` / `ffprobe`.

> **Note**: `ffmpeg` and `ffprobe` are **not** included in this repository or installed by `uv sync` (Python dependencies). You must install them separately on your system `PATH` or place the binaries in `bin/` (or set `PLATE_BIN_DIR`).

```bash
uv venv .venv --python 3.11

# Intel NPU / iGPU / CPU (Native OpenVINO):
uv sync --extra openvino

# Linux VPS / pure CPU:
# uv sync --extra cpu

# NVIDIA GPU:
# uv sync --extra cuda
```

Download ONNX models from `plate-blur-builder` Releases into `models/`:

```bash
gh release download --repo Try7x7/plate-blur-builder --pattern "*.onnx" --dir models --clobber
```

> `config.py` automatically prefers `models/plate_v1l.onnx` (640×640) if present, falling back to `models/plate_v1m.onnx` (960×960), alongside `models/yolo11s.onnx` (640×640) for vehicle detection.

## Usage

### 1. Web UI & Keyframe Editor

```bash
# Windows (with auto-restart on watchdog exit 88):
start.bat

# Linux / macOS:
./start.sh

# Or run uvicorn directly:
.venv/Scripts/python -m uvicorn web.server:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` in your browser to upload videos, run Pass 1 / Pass 2 jobs, inspect tracks and raw detections, edit keyframes, and export blurred MP4s.

### 2. CLI Pipeline

```bash
# Pass 1: Detect & track -> tracks.json (+ raw_detections.json)
python -m core.pass1_detect \
  --input workspace/inputs/sample.MOV \
  --tracks workspace/tracks/sample.tracks.json \
  --targets plate

# Optional flags: --full-frame, --flip-tta, --no-high-precision

# Pass 2: Render blurred video from tracks.json
python -m core.pass2_render \
  --input workspace/inputs/sample.MOV \
  --tracks workspace/tracks/sample.tracks.json \
  --output workspace/outputs/sample_blurred.mp4

# Optional flag: --draw-boxes (draw green debug rectangles)
```

## Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `PLATE_EP` | *(auto)* | Force inference backend: `cpu`, `cuda`, or `openvino` |
| `PLATE_OV_DEVICE` | *(auto: NPU→GPU→CPU)* | Native OpenVINO target device (`NPU`, `GPU`, `CPU`) |
| `PLATE_THREADS` | `8` | ONNX Runtime `intra_op_num_threads` |
| `PLATE_MODELS_DIR` | `./models` | Directory containing `.onnx` model files |
| `PLATE_BIN_DIR` | `./bin` | Directory searched before `PATH` for `ffmpeg` / `ffprobe` |
| `PLATE_WORKSPACE_DIR` | `./workspace` | Directory for `inputs/`, `tracks/`, `outputs/`, `queue.json` |
| `PLATE_VIDEO_CODEC` | `libx264` | Pass 2 output video codec |
| `PLATE_VIDEO_PRESET` | `medium` | FFmpeg encoder preset |
| `PLATE_VIDEO_CRF` | `20` | FFmpeg CRF quality factor |
| `PLATE_AUTH_TOKEN` | *(empty)* | Optional Bearer / query token to protect Web API endpoints |
| `PLATE_MAX_UPLOAD_MB` | `2048` | Max video upload size (MB) in Web server |
| `PLATE_JOB_TIMEOUT_SEC` | `3600` | Per-job subprocess timeout (seconds) |
| `PLATE_HOST` / `PLATE_PORT` | `127.0.0.1` / `8000` | Bind host & port used by `start.sh` |

## Development & Testing

```bash
# Run unit & regression test suite
pytest tests -v

# Lint check
ruff check .
```

## License

AGPL-3.0. See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
