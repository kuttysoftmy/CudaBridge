"""Top-level lazy pynvml shim exposed when running under `cuda-bridge run`."""

from __future__ import annotations

from typing import Any


def __getattr__(name: str) -> Any:
    from cuda_bridge import nvml_shim

    return getattr(nvml_shim, name)
