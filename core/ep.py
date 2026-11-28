"""Inference session factory supporting ONNX Runtime (CPU/CUDA) and native OpenVINO."""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

import config

PRIORITY = [
    "CUDAExecutionProvider",
    "CPUExecutionProvider",
]

_EP_MAP = {
    "cpu": "CPUExecutionProvider",
    "cuda": "CUDAExecutionProvider",
}


@dataclass(frozen=True)
class _InputMeta:
    name: str


class NativeOpenVINOSession:
    """Minimal InferenceSession-compatible wrapper over native openvino.Core."""

    def __init__(
        self, model_path: str, device: str | None = None, input_size: int | None = None
    ) -> None:
        import openvino as ov

        core = ov.Core()
        cache_dir = config.MODELS_DIR / ".ov_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        core.set_property({"CACHE_DIR": str(cache_dir)})

        avail = core.available_devices
        requested = (device or os.environ.get("PLATE_OV_DEVICE") or "").strip().upper()
        if not requested:
            for cand in ("NPU", "GPU", "CPU"):
                if cand in avail:
                    requested = cand
                    break
            else:
                requested = "CPU"

        model = core.read_model(model_path)
        if input_size is not None and model.inputs[0].partial_shape.is_dynamic:
            model.reshape({model.inputs[0].any_name: [1, 3, input_size, input_size]})
        try:
            self._compiled = core.compile_model(model, requested)
            self._device = requested
        except Exception as exc:
            if requested == "CPU":
                raise
            warnings.warn(
                f"[ep] OpenVINO failed on device {requested!r} ({exc}); falling back to CPU",
                RuntimeWarning,
                stacklevel=2,
            )
            self._compiled = core.compile_model(model, "CPU")
            self._device = "CPU"

        self._input_names = [inp.any_name for inp in self._compiled.inputs]
        self._output_ports = list(self._compiled.outputs)

    def get_inputs(self) -> list[_InputMeta]:
        return [_InputMeta(name=n) for n in self._input_names]

    def get_providers(self) -> list[str]:
        return [f"OpenVINONative({self._device})"]

    def run(self, _output_names: Any, input_feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        res = self._compiled(input_feed)
        return [np.array(res[port], copy=True) for port in self._output_ports]


def _create_ort_session(model_str: str, forced: str) -> Any:
    import onnxruntime as ort

    avail = ort.get_available_providers()
    if forced:
        if forced not in _EP_MAP:
            raise ValueError(
                f"Unsupported PLATE_EP={forced!r}; expected {list(_EP_MAP)} or openvino"
            )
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


def create_session(model_path: str | Path, input_size: int | None = None) -> Any:
    """Create an inference session using native OpenVINO or ONNX Runtime."""
    model_str = str(model_path)
    forced = (os.environ.get("PLATE_EP") or "").strip().lower()

    if forced == "openvino":
        sess = NativeOpenVINOSession(model_str, input_size=input_size)
        print(f"[ep] {model_str} -> {sess.get_providers()}")
        return sess

    if forced in ("cpu", "cuda"):
        return _create_ort_session(model_str, forced)

    # Auto-detect: prefer ONNX Runtime if installed, otherwise native OpenVINO
    try:
        import onnxruntime  # noqa: F401

        return _create_ort_session(model_str, forced="")
    except ImportError:
        sess = NativeOpenVINOSession(model_str, input_size=input_size)
        print(f"[ep] {model_str} -> {sess.get_providers()}")
        return sess
