"""CudaBridge: Zero-modification CUDA-to-DirectML/MPS compatibility shim for Windows & macOS."""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch

from cuda_bridge.backend import BridgeConfig, detect_config, directml_available, mps_available
from cuda_bridge.patcher import apply_patches, get_state, remove_patches, resolve_device

__version__ = "0.2.0"
__all__ = [
    "__version__",
    "enable",
    "disable",
    "is_enabled",
    "get_device",
    "resolve_device",
    "status",
    "directml_available",
    "mps_available",
]


def enable(
    backend: Optional[str] = None,
    device_index: int = 0,
    spoof_nvidia: Optional[bool] = None,
    downcast_bf16: Optional[bool] = None,
) -> BridgeConfig:
    """Activate CUDA-to-DirectML/CPU redirection on the current PyTorch runtime."""
    cfg = detect_config(
        backend=backend,
        device_index=device_index,
        spoof_nvidia=spoof_nvidia,
        downcast_bf16=downcast_bf16,
    )
    apply_patches(cfg)
    return cfg


def disable() -> None:
    """Restore PyTorch's original unpatched behavior."""
    remove_patches()


def is_enabled() -> bool:
    """Return True if CudaBridge hooks are currently active."""
    return bool(get_state()["enabled"])


def get_device() -> torch.device:
    """Return the active target PyTorch device (DirectML GPU or CPU)."""
    st = get_state()
    if st["config"] is not None:
        return st["config"].device
    return detect_config().device


def status() -> Dict[str, Any]:
    """Return structured status information for diagnostics."""
    st = get_state()
    cfg: Optional[BridgeConfig] = st["config"] or detect_config()
    return {
        "version": __version__,
        "enabled": st["enabled"],
        "backend": cfg.backend,
        "device": str(cfg.device),
        "raw_gpu_name": cfg.raw_gpu_name,
        "reported_gpu_name": cfg.reported_gpu_name,
        "total_memory_gb": round(cfg.total_memory_bytes / (1024**3), 2),
        "directml_available": directml_available(),
        "mps_available": mps_available(),
        "torch_version": torch.__version__,
    }
