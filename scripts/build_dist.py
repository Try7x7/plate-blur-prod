"""Build per-backend distribution archives (app-cpu, app-dml, app-cuda, app-openvino)."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST_DIR = ROOT / "dist"

COPY_PATHS = [
    "core",
    "web",
    "config.py",
    "pyproject.toml",
    "uv.lock",
    "start.bat",
    "start.sh",
    "LICENSE",
    "THIRD_PARTY_NOTICES.md",
    "README.md",
]


def _copy_tree(src: Path, dst: Path) -> None:
    if src.is_dir():
        shutil.copytree(
            src,
            dst,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache"),
            dirs_exist_ok=True,
        )
    elif src.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def build_dist(extra: str, platform_tag: str, archive_format: str = "zip") -> Path:
    """Assemble a clean per-backend distribution directory and archive it."""
    stage_name = f"app-{platform_tag}-{extra}"
    stage_dir = DIST_DIR / stage_name
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    for rel in COPY_PATHS:
        _copy_tree(ROOT / rel, stage_dir / rel)

    # Copy ONNX models if present
    models_src = ROOT / "models"
    if models_src.is_dir():
        models_dst = stage_dir / "models"
        models_dst.mkdir(parents=True, exist_ok=True)
        for onnx_file in models_src.glob("*.onnx"):
            shutil.copy2(onnx_file, models_dst / onnx_file.name)

    # Copy optional bundled ffmpeg/ffprobe binaries
    bin_src = ROOT / "bin"
    if bin_src.is_dir():
        _copy_tree(bin_src, stage_dir / "bin")

    # Export exact locked requirements for this extra
    req_path = stage_dir / "requirements.txt"
    subprocess.run(
        ["uv", "export", "--locked", "--extra", extra, "--no-dev", "-o", str(req_path)],
        cwd=str(ROOT),
        check=True,
    )

    if archive_format == "dir":
        return stage_dir

    zip_path = DIST_DIR / f"{stage_name}.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(stage_dir.rglob("*")):
            if file_path.is_file():
                zf.write(file_path, arcname=f"{stage_name}/{file_path.relative_to(stage_dir)}")
    print(f"[dist] Created {zip_path}")
    return zip_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Build per-backend distribution package")
    parser.add_argument("--extra", required=True, choices=["cpu", "dml", "cuda", "openvino"])
    parser.add_argument("--platform", default="win", choices=["win", "linux"])
    parser.add_argument("--format", default="zip", choices=["zip", "dir"])
    args = parser.parse_args()
    build_dist(extra=args.extra, platform_tag=args.platform, archive_format=args.format)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
