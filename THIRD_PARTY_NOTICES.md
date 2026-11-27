# Third-Party Notices

This repository (`plate-blur-prod`) integrates or bundles the following third-party components:

1. **ONNX Models (`yolo11s.onnx`, `plate_v1m.onnx`)**
   - Built and published by `plate-blur-builder` from:
     - `ultralytics/assets` `yolo11s.pt` (tag `v8.3.0`, AGPL-3.0)
     - `dsdtx/video_license_plates_blur` `license-plate-finetune-v1m.pt` (tag `model-v2.0`, no explicit upstream OSI license file)

2. **FFmpeg / FFprobe**
   - External binary dependency (`PATH` or `bin/`). Depending on the build configuration (`--enable-gpl` / `libx264`), FFmpeg binaries are subject to GPL-2.0+ or LGPL-2.1+. Ensure matching source/license notices are included when redistributing `bin/ffmpeg` and `bin/ffprobe`.

3. **Python Runtime Dependencies**
   - `onnxruntime` / `onnxruntime-directml` / `onnxruntime-gpu` / `onnxruntime-openvino` (MIT)
   - `opencv-python-headless` (Apache-2.0)
   - `numpy`, `scipy` (BSD-3-Clause)
   - `fastapi`, `uvicorn` (MIT / BSD-3-Clause)
