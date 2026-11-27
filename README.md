# plate-blur-prod

Lightweight, cross-platform multi-target video blurring pipeline (`plate`, and extensible `face` / `sign` detectors) powered by ONNX Runtime — **without `torch`, `ultralytics`, or C++-compiled `lap`**.

## Architecture

- **Two-pass pipeline**:
  - **Pass 1 (`python -m core.pass1_detect`)**: Constant-FPS decoding via `ffmpeg`, vehicle + plate detection (with vehicle crop zoom-in & optional flip TTA), quality filtering, pure NumPy+SciPy ByteTrack tracking, keyframe simplification, and atomic `tracks.json` (v2) output.
  - **Pass 2 (`python -m core.pass2_render`)**: Reads `tracks.json` (zero ONNX/ML imports), interpolates boxes per frame, applies blur, and encodes MP4 with metadata tags.
- **Web Editor (`web/server.py`)**: FastAPI backend + `<video>` / `<canvas>` keyframe editor with frame-exact `/frame?idx=N` stepping and Windows sleep/wake watchdog.
- **Single codebase, mutually exclusive hardware builds**:
  - `dml` — Windows default (`onnxruntime-directml`, AMD/Intel/NVIDIA fallback)
  - `cpu` — Linux VPS / pure CPU (`onnxruntime`)
  - `cuda` — NVIDIA GPU (`onnxruntime-gpu`)
  - `openvino` — Intel platform (`onnxruntime-openvino`)

## Setup

Requires Python 3.11, [`uv`](https://docs.astral.sh/uv/), and `ffmpeg` / `ffprobe` in `PATH` (or `bin/`).

```bash
uv venv .venv --python 3.11

# Windows (default DirectML):
uv sync --extra dml

# Linux VPS / CPU:
# uv sync --extra cpu

# NVIDIA / Intel:
# uv sync --extra cuda
# uv sync --extra openvino
```

Download ONNX models from `plate-blur-builder` Releases into `models/`:

```bash
gh release download --repo Try7x7/plate-blur-builder --pattern "*.onnx" --dir models --clobber
```

Override Execution Provider at runtime if needed:

```bash
PLATE_EP=cpu python -m core.pass1_detect ...
```

## License

AGPL-3.0. See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
