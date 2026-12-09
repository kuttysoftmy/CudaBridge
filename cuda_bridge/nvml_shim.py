"""Lightweight pynvml-compatible shim backed by CudaBridge / Windows WDDM info."""

from __future__ import annotations

from dataclasses import dataclass

from cuda_bridge.backend import detect_config, get_memory_info

NVML_SUCCESS = 0
NVML_TEMPERATURE_GPU = 0


class NVMLError(RuntimeError):
    """Compatibility exception matching pynvml.NVMLError."""


@dataclass(frozen=True)
class _MemoryInfo:
    total: int
    free: int
    used: int


@dataclass(frozen=True)
class _Utilization:
    gpu: int
    memory: int


def nvmlInit() -> None:
    """Initialize virtual NVML context."""


def nvmlShutdown() -> None:
    """Shutdown virtual NVML context."""


def nvmlDeviceGetCount() -> int:
    """Return 1 bridged GPU device."""
    return 1


def nvmlDeviceGetHandleByIndex(index: int = 0) -> int:
    """Return device index handle."""
    if index != 0:
        raise NVMLError(f"Invalid GPU index: {index}")
    return 0


def nvmlDeviceGetName(handle: int = 0) -> str:
    """Return active GPU name."""
    return detect_config().reported_gpu_name


def nvmlDeviceGetMemoryInfo(handle: int = 0) -> _MemoryInfo:
    """Return shared/GPU memory statistics in bytes."""
    free_b, total_b = get_memory_info(handle)
    return _MemoryInfo(total=total_b, free=free_b, used=max(0, total_b - free_b))


def nvmlDeviceGetUtilizationRates(handle: int = 0) -> _Utilization:
    """Return approximate utilization placeholder."""
    return _Utilization(gpu=0, memory=0)


def nvmlDeviceGetTemperature(handle: int = 0, sensor: int = NVML_TEMPERATURE_GPU) -> int:
    """Return safe nominal temperature placeholder when EC sensor isn't queried."""
    return 50


def nvmlSystemGetDriverVersion() -> str:
    """Return compatibility CUDA/driver string."""
    return "550.54.14"


def nvmlSystemGetCUDAVersion() -> int:
    """Return encoded CUDA 12.4 version integer."""
    return 12040
