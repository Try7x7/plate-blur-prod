"""Windows sleep/wake watchdog to prevent ONNX Runtime thread-pool spin after resume."""

from __future__ import annotations

import os
import sys
import threading
import time
from collections.abc import Callable

EXIT_CODE_WAKE_RESTART = 88


def start_watchdog(
    on_wake: Callable[[], None] | None = None,
    poll_interval: float = 5.0,
    jump_threshold: float = 30.0,
) -> threading.Thread | None:
    """Start background sleep/wake watchdog on Windows; no-op on other platforms."""
    if sys.platform != "win32":
        return None

    def _loop() -> None:
        last = time.time()
        while True:
            time.sleep(poll_interval)
            now = time.time()
            delta = now - last
            last = now
            if delta > jump_threshold:
                print(
                    f"[watchdog] System clock jump detected ({delta:.1f}s > {jump_threshold}s); "
                    "cleaning up and exiting with code 88 for restart.",
                    flush=True,
                )
                if on_wake is not None:
                    try:
                        on_wake()
                    except Exception as exc:
                        print(f"[watchdog] Cleanup error: {exc}", flush=True)
                os._exit(EXIT_CODE_WAKE_RESTART)

    t = threading.Thread(target=_loop, name="sleep-watchdog", daemon=True)
    t.start()
    return t
