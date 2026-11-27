"""Windows execution state helper to prevent system sleep during batch jobs."""

from __future__ import annotations

import contextlib
import ctypes
import sys
from collections.abc import Iterator

_ES_CONTINUOUS = 0x80000000
_ES_SYSTEM_REQUIRED = 0x00000001


@contextlib.contextmanager
def prevent_sleep() -> Iterator[None]:
    """Prevent OS idle sleep on Windows while keeping the display free to turn off."""
    if sys.platform != "win32":
        yield
        return

    kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
    kernel32.SetThreadExecutionState(_ES_CONTINUOUS | _ES_SYSTEM_REQUIRED)
    try:
        yield
    finally:
        kernel32.SetThreadExecutionState(_ES_CONTINUOUS)
