"""Tests for FastAPI web server (no onnxruntime import, path traversal protection)."""

from __future__ import annotations

import subprocess
import sys

from fastapi.testclient import TestClient

from web.server import app


def test_server_and_pass2_do_not_import_onnxruntime() -> None:
    code = (
        "import sys, web.server, core.pass2_render; "
        "assert 'onnxruntime' not in sys.modules, 'onnxruntime must not be imported'; "
        "assert 'openvino' not in sys.modules, 'openvino must not be imported'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_list_videos_and_reject_path_traversal() -> None:
    with TestClient(app) as client:
        r = client.get("/api/videos")
        assert r.status_code == 200
        assert isinstance(r.json(), list)

        r_bad = client.get("/api/videos/..%2F..%2Fetc/tracks")
        assert r_bad.status_code in (400, 404)

        r_bad2 = client.post("/api/videos/bad$id/detect")
        assert r_bad2.status_code == 400
