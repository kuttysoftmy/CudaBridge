"""Hardware detection and DirectML/CPU backend selection for CudaBridge."""

from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass
from typing import Optional, Tuple

import torch

try:
    import torch_directml  # type: ignore

    _HAS_DIRECTML_PKG = True
except ImportError:
    torch_directml = None
    _HAS_DIRECTML_PKG = False


@dataclass(frozen=True)
class BridgeConfig:
    """Active runtime configuration for CudaBridge."""

    backend: str  # "dml" or "cpu"
    device_index: int
    device: torch.device
    raw_gpu_name: str
    reported_gpu_name: str
    total_memory_bytes: int
    spoof_nvidia: bool
    downcast_bf16: bool


def _windows_memory_bytes() -> Tuple[int, int]:
    """Return (avail_physical_bytes, total_physical_bytes) on Windows."""

    class _MemoryStatusEx(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    if os.name != "nt":
        return (4 * 1024**3, 8 * 1024**3)

    stat = _MemoryStatusEx()
    stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
    if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
        return int(stat.ullAvailPhys), int(stat.ullTotalPhys)
    return (4 * 1024**3, 8 * 1024**3)


def directml_available() -> bool:
    """Return True if torch-directml is installed and detects at least one GPU."""
    if not _HAS_DIRECTML_PKG or torch_directml is None:
        return False
    try:
        return bool(torch_directml.is_available() and torch_directml.device_count() > 0)
    except Exception:
        return False


def get_memory_info(device_index: int = 0) -> Tuple[int, int]:
    """Return (free_bytes, total_bytes) for DirectML or shared iGPU RAM."""
    avail_phys, total_phys = _windows_memory_bytes()
    # WDDM allows integrated GPUs up to 50% of system RAM as shared GPU memory.
    shared_total = max(2 * 1024**3, total_phys // 2)

    if directml_available() and torch_directml is not None:
        try:
            mem = torch_directml.gpu_memory(device_index)
            if mem and mem[0] > 0:
                dedicated_total = int(mem[0] * 1024 * 1024)
                dedicated_used = int(mem[1] * 1024 * 1024) if len(mem) > 1 else 0
                return max(0, dedicated_total - dedicated_used), dedicated_total
        except Exception:
            pass

    free_shared = min(avail_phys, shared_total)
    return int(free_shared), int(shared_total)


def detect_config(
    backend: Optional[str] = None,
    device_index: int = 0,
    spoof_nvidia: Optional[bool] = None,
    downcast_bf16: Optional[bool] = None,
) -> BridgeConfig:
    """Resolve the active backend and device metadata from args or env vars."""
    requested = (backend or os.environ.get("CUDA_BRIDGE_BACKEND", "auto")).strip().lower()
    if spoof_nvidia is None:
        spoof_nvidia = os.environ.get("CUDA_BRIDGE_SPOOF_NVIDIA", "0").strip() in ("1", "true", "yes")
    if downcast_bf16 is None:
        downcast_bf16 = os.environ.get("CUDA_BRIDGE_DOWNCAST_BF16", "1").strip() in ("1", "true", "yes")

    has_dml = directml_available()
    if requested == "auto":
        active_backend = "dml" if has_dml else "cpu"
    elif requested == "dml":
        if not has_dml:
            raise RuntimeError("CUDA_BRIDGE_BACKEND=dml requested, but torch-directml GPU is unavailable.")
        active_backend = "dml"
    elif requested == "cpu":
        active_backend = "cpu"
    else:
        raise ValueError(f"Unsupported backend {requested!r}; expected 'auto', 'dml', or 'cpu'.")

    if active_backend == "dml" and torch_directml is not None:
        count = torch_directml.device_count()
        idx = device_index if 0 <= device_index < count else 0
        raw_name = torch_directml.device_name(idx).replace("\x00", "").strip()
        target_device = torch_directml.device(idx)
    else:
        idx = 0
        raw_name = "CPU Fallback"
        target_device = torch.device("cpu")

    if spoof_nvidia:
        reported_name = f"NVIDIA GeForce GTX 1650 (CudaBridge -> {raw_name})"
    else:
        reported_name = f"{raw_name} ({active_backend.upper()} via CudaBridge)"

    _, total_mem = get_memory_info(idx)
    return BridgeConfig(
        backend=active_backend,
        device_index=idx,
        device=target_device,
        raw_gpu_name=raw_name,
        reported_gpu_name=reported_name,
        total_memory_bytes=total_mem,
        spoof_nvidia=spoof_nvidia,
        downcast_bf16=downcast_bf16,
    )
