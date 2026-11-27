"""ONNX Runtime Execution Provider probing and session factory."""

from __future__ import annotations

import os
import warnings
from pathlib import Path

import onnxruntime as ort

import config

PRIORITY = [
    "CUDAExecutionProvider",
    "OpenVINOExecutionProvider",
    "CPUExecutionProvider",
]

_EP_MAP = {
    "cpu": "CPUExecutionProvider",
    "cuda": "CUDAExecutionProvider",
    "openvino": "OpenVINOExecutionProvider",
}


def create_session(model_path: str | Path) -> ort.InferenceSession:
    """Create an ONNX Runtime InferenceSession with EP priority and explicit fallback warning."""
    model_str = str(model_path)
    avail = ort.get_available_providers()
    forced = (os.environ.get("PLATE_EP") or "").strip().lower()
    if forced:
        if forced not in _EP_MAP:
            raise ValueError(f"Unsupported PLATE_EP={forced!r}; expected one of {list(_EP_MAP)}")
        target = _EP_MAP[forced]
        providers = (
            [target] if target == "CPUExecutionProvider" else [target, "CPUExecutionProvider"]
        )
    else:
        providers = [p for p in PRIORITY if p in avail] or ["CPUExecutionProvider"]

    so = ort.SessionOptions()
    so.enable_mem_pattern = False
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    if config.CPU_THREADS > 0:
        so.intra_op_num_threads = config.CPU_THREADS
        so.inter_op_num_threads = 1

    try:
        sess = ort.InferenceSession(model_str, so, providers=providers)
    except Exception as exc:
        if providers == ["CPUExecutionProvider"]:
            raise
        warnings.warn(
            f"[ep] Failed to initialize providers {providers} for {model_str}: {exc}; "
            "falling back to CPUExecutionProvider",
            RuntimeWarning,
            stacklevel=2,
        )
        sess = ort.InferenceSession(model_str, so, providers=["CPUExecutionProvider"])

    actual = sess.get_providers()
    if providers[0] != "CPUExecutionProvider" and providers[0] not in actual:
        warnings.warn(
            f"[ep] Preferred provider {providers[0]} unavailable for {model_str}; using {actual}",
            RuntimeWarning,
            stacklevel=2,
        )
    print(f"[ep] {model_str} -> {actual}")
    return sess
