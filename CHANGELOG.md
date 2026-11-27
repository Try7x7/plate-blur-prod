# Changelog

All notable changes to `plate-blur-prod` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

## [0.1.0] - 2026-11-27

### Added
- Initialized `plate-blur-prod` with `pyproject.toml` (Python 3.11, mutually exclusive `cpu` / `dml` / `cuda` / `openvino` extras), `LICENSE` (AGPL-3.0), `THIRD_PARTY_NOTICES.md`, `README.md`, and `CHANGELOG.md`.
- Implemented `config.py`, `core/power.py`, `core/video_io.py`, `core/tracks_io.py`, `core/ep.py`, and pluggable `core/detectors/` (`PlateDetector` with vehicle-crop zoom-in & flip TTA, plus `FaceDetector` and `SignDetector` placeholders).
- Implemented `core/quality_filter.py` (min pixel size & Laplacian sharpness) and `core/tracker.py` (NumPy+SciPy ByteTrack, interpolation/extrapolation, keyframe simplification, and `needs_review` flagging).
- Implemented `core/pass1_detect.py` and `core/pass2_render.py` CLIs.
- Implemented `web/server.py`, `web/watchdog.py`, `web/static/index.html`, `web/static/editor.html`, `start.bat`, and `start.sh`.
- Implemented `scripts/build_dist.py`, `scripts/bootstrap_github.ps1`, and GitHub Actions CI, CodeQL, Dependency Review, Security Scan, OSSF Scorecard, and Release workflows.
