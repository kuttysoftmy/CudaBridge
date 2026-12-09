"""Monkey-patching engine redirecting PyTorch CUDA calls to DirectML or CPU."""

from __future__ import annotations

import contextlib
import functools
import os
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple

import torch

from cuda_bridge.backend import BridgeConfig, get_memory_info

_STATE: Dict[str, Any] = {
    "enabled": False,
    "config": None,
    "current_device": 0,
    "originals": {},
}

_CUDA_TENSOR_TYPES: Dict[str, torch.dtype] = {
    "FloatTensor": torch.float32,
    "DoubleTensor": torch.float64,
    "HalfTensor": torch.float16,
    "BFloat16Tensor": torch.float32,  # downcast safely for DirectML
    "LongTensor": torch.int64,
    "IntTensor": torch.int32,
    "ShortTensor": torch.int16,
    "CharTensor": torch.int8,
    "ByteTensor": torch.uint8,
    "BoolTensor": torch.bool,
}

_FACTORY_NAMES = (
    "zeros",
    "ones",
    "empty",
    "full",
    "randn",
    "rand",
    "randint",
    "randperm",
    "arange",
    "linspace",
    "logspace",
    "eye",
    "normal",
    "tensor",
    "as_tensor",
)


@dataclass(frozen=True)
class _DeviceProperties:
    name: str
    major: int
    minor: int
    total_memory: int
    multi_processor_count: int
    is_integrated: int = 1
    is_multi_gpu_board: int = 0

    def __repr__(self) -> str:
        gb = self.total_memory / (1024**3)
        return (
            f"_CudaDeviceProperties(name='{self.name}', major={self.major}, minor={self.minor}, "
            f"total_memory={gb:.2f}GB, multi_processor_count={self.multi_processor_count})"
        )


class _DeviceContext:
    """Context manager for `with torch.cuda.device(idx):`."""

    def __init__(self, device: Any) -> None:
        self._new = _parse_device_index(device)
        self._prev = _STATE["current_device"]

    def __enter__(self) -> "_DeviceContext":
        _STATE["current_device"] = self._new
        return self

    def __exit__(self, *_exc: Any) -> None:
        _STATE["current_device"] = self._prev


_StreamBase = getattr(getattr(torch, "_streambase", None), "_StreamBase", object)
_EventBase = getattr(getattr(torch, "_streambase", None), "_EventBase", object)


class _CudaStream(_StreamBase):  # type: ignore[misc,valid-type]
    """Lightweight compatibility stub for torch.cuda.Stream."""

    def __new__(cls, device: Any = None, priority: int = 0) -> "_CudaStream":
        return object.__new__(cls)

    def __init__(self, device: Any = None, priority: int = 0) -> None:
        self.device = resolve_device(device or "cuda:0")
        self.priority = priority

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _CudaStream) and self.device == other.device and self.priority == other.priority

    def synchronize(self) -> None:
        pass

    def wait_stream(self, stream: Any) -> None:
        pass

    def wait_event(self, event: Any) -> None:
        pass

    def record_event(self, event: Any = None) -> "_CudaEvent":
        ev = event or _CudaEvent()
        ev.record(self)
        return ev

    def query(self) -> bool:
        return True

    def __enter__(self) -> "_CudaStream":
        return self

    def __exit__(self, *_exc: Any) -> None:
        pass


class _CudaEvent(_EventBase):  # type: ignore[misc,valid-type]
    """Lightweight compatibility stub for torch.cuda.Event."""

    def __new__(cls, enable_timing: bool = False, blocking: bool = False, interprocess: bool = False) -> "_CudaEvent":
        return object.__new__(cls)

    def __init__(self, enable_timing: bool = False, blocking: bool = False, interprocess: bool = False) -> None:
        self.enable_timing = enable_timing
        self._timestamp = 0.0

    def record(self, stream: Any = None) -> None:
        import time

        self._timestamp = time.perf_counter()

    def wait(self, stream: Any = None) -> None:
        pass

    def query(self) -> bool:
        return True

    def synchronize(self) -> None:
        pass

    def elapsed_time(self, end_event: "_CudaEvent") -> float:
        return max(0.0, (end_event._timestamp - self._timestamp) * 1000.0)


class _AutocastShim(contextlib.ContextDecorator):
    """Safe no-op autocast wrapper when scripts request CUDA AMP on DirectML/CPU."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.enabled = False

    def __enter__(self) -> "_AutocastShim":
        return self

    def __exit__(self, *_exc: Any) -> None:
        pass


class _GradScalerShim:
    """Pass-through GradScaler replacement when running without native CUDA AMP."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._scale = 1.0

    def scale(self, outputs: Any) -> Any:
        return outputs

    def unscale_(self, optimizer: Any) -> None:
        pass

    def step(self, optimizer: Any, *args: Any, **kwargs: Any) -> Any:
        return optimizer.step(*args, **kwargs)

    def update(self, new_scale: Any = None) -> None:
        pass

    def is_enabled(self) -> bool:
        return False

    def get_scale(self) -> float:
        return self._scale

    def state_dict(self) -> Dict[str, Any]:
        return {"scale": self._scale}

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        self._scale = float(state_dict.get("scale", 1.0))


class _CudaTensorFactory:
    """Emulates legacy constructors like torch.cuda.FloatTensor(...)."""

    def __init__(self, dtype: torch.dtype) -> None:
        self.dtype = dtype

    def __call__(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        cfg: BridgeConfig = _STATE["config"]
        dtype = torch.float32 if (cfg.downcast_bf16 and self.dtype == torch.bfloat16) else self.dtype
        if len(args) == 1 and isinstance(args[0], torch.Tensor):
            return _ORIG_TENSOR_TO(args[0], device=cfg.device, dtype=dtype)
        if args and all(isinstance(a, int) for a in args):
            return torch.empty(*args, dtype=dtype, device=cfg.device)
        if not args:
            return torch.empty(0, dtype=dtype, device=cfg.device)
        return torch.tensor(args[0], dtype=dtype, device=cfg.device, **kwargs)


def _ORIG_TENSOR_TO(tensor: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
    return _STATE["originals"]["Tensor.to"](tensor, *args, **kwargs)


def _parse_device_index(device: Any) -> int:
    if device is None:
        return int(_STATE["current_device"])
    if isinstance(device, int):
        return device
    if isinstance(device, torch.device):
        return 0 if device.index is None else int(device.index)
    if isinstance(device, str) and ":" in device:
        try:
            return int(device.split(":", 1)[1])
        except ValueError:
            return 0
    return 0


def _is_cuda_device(dev: Any) -> bool:
    if isinstance(dev, torch.device):
        return dev.type == "cuda"
    if isinstance(dev, str):
        return dev == "cuda" or dev.startswith("cuda:")
    return False


def resolve_device(device: Any) -> Any:
    """Translate any CUDA device specifier to the active CudaBridge device."""
    cfg: Optional[BridgeConfig] = _STATE["config"]
    if cfg is None:
        return device
    if _is_cuda_device(device):
        return cfg.device
    if isinstance(device, int):
        return cfg.device
    return device


def _sanitize_dtype(dtype: Any, cfg: BridgeConfig) -> Any:
    if cfg.downcast_bf16 and dtype == torch.bfloat16:
        return torch.float32
    return dtype


def _rewrite_to_args(args: Tuple[Any, ...], kwargs: Dict[str, Any], cfg: BridgeConfig) -> Tuple[Tuple[Any, ...], Dict[str, Any]]:
    new_args = list(args)
    new_kwargs = dict(kwargs)

    if new_args and (_is_cuda_device(new_args[0]) or isinstance(new_args[0], int)):
        new_args[0] = cfg.device
    elif new_args and new_args[0] == torch.bfloat16 and cfg.downcast_bf16:
        new_args[0] = torch.float32

    if "device" in new_kwargs and (_is_cuda_device(new_kwargs["device"]) or isinstance(new_kwargs["device"], int)):
        new_kwargs["device"] = cfg.device
    if "dtype" in new_kwargs:
        new_kwargs["dtype"] = _sanitize_dtype(new_kwargs["dtype"], cfg)
    return tuple(new_args), new_kwargs


def _wrap_factory(orig_fn: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(orig_fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        cfg: Optional[BridgeConfig] = _STATE["config"]
        if cfg is not None:
            if "device" in kwargs and _is_cuda_device(kwargs["device"]):
                kwargs = dict(kwargs)
                kwargs["device"] = cfg.device
            if "dtype" in kwargs and cfg.downcast_bf16 and kwargs["dtype"] == torch.bfloat16:
                kwargs = dict(kwargs)
                kwargs["dtype"] = torch.float32
        return orig_fn(*args, **kwargs)

    return wrapper


def _wrap_adam_init(orig_init: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(orig_init)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        cfg: Optional[BridgeConfig] = _STATE["config"]
        # DirectML lacks aten::lerp.Scalar_out used by foreach=True, causing 5x CPU-fallback slowdowns.
        if cfg is not None and cfg.backend == "dml" and kwargs.get("foreach", None) is None:
            kwargs = dict(kwargs)
            kwargs["foreach"] = False
        return orig_init(self, *args, **kwargs)

    return wrapper


def apply_patches(cfg: BridgeConfig) -> None:
    """Install all CUDA redirection hooks onto `torch`."""
    if _STATE["enabled"]:
        _STATE["config"] = cfg
        return

    orig: Dict[str, Any] = {}
    _STATE["config"] = cfg
    _STATE["originals"] = orig

    # Save and patch Tensor / Module device movement methods
    if cfg.backend == "mps":
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    orig["Tensor.to"] = torch.Tensor.to
    orig["Tensor.cuda"] = torch.Tensor.cuda
    orig["Tensor.type"] = torch.Tensor.type
    orig["Module.to"] = torch.nn.Module.to
    orig["Module.cuda"] = torch.nn.Module.cuda

    def _tensor_to(self: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        na, nkw = _rewrite_to_args(args, kwargs, _STATE["config"])
        return orig["Tensor.to"](self, *na, **nkw)

    def _tensor_cuda(self: torch.Tensor, device: Any = None, non_blocking: bool = False, **_kw: Any) -> torch.Tensor:
        return orig["Tensor.to"](self, _STATE["config"].device, non_blocking=non_blocking)

    def _tensor_type(self: torch.Tensor, dtype: Any = None, non_blocking: bool = False, **kwargs: Any) -> Any:
        if isinstance(dtype, str) and dtype.startswith("torch.cuda."):
            short = dtype.split(".")[-1]
            if short in _CUDA_TENSOR_TYPES:
                return orig["Tensor.to"](self, device=_STATE["config"].device, dtype=_CUDA_TENSOR_TYPES[short])
        return orig["Tensor.type"](self, dtype, non_blocking=non_blocking, **kwargs)

    def _module_to(self: torch.nn.Module, *args: Any, **kwargs: Any) -> torch.nn.Module:
        na, nkw = _rewrite_to_args(args, kwargs, _STATE["config"])
        return orig["Module.to"](self, *na, **nkw)

    def _module_cuda(self: torch.nn.Module, device: Any = None) -> torch.nn.Module:
        return orig["Module.to"](self, _STATE["config"].device)

    torch.Tensor.to = _tensor_to  # type: ignore[method-assign]
    torch.Tensor.cuda = _tensor_cuda  # type: ignore[method-assign]
    torch.Tensor.type = _tensor_type  # type: ignore[method-assign]
    torch.nn.Module.to = _module_to  # type: ignore[method-assign]
    torch.nn.Module.cuda = _module_cuda  # type: ignore[method-assign]

    # Patch common tensor creation factories
    for fname in _FACTORY_NAMES:
        if hasattr(torch, fname):
            orig[f"torch.{fname}"] = getattr(torch, fname)
            setattr(torch, fname, _wrap_factory(orig[f"torch.{fname}"]))

    # Patch torch.load map_location="cuda" and torch.Generator("cuda")
    orig["torch.load"] = torch.load

    @functools.wraps(orig["torch.load"])
    def _torch_load(*args: Any, **kwargs: Any) -> Any:
        if "map_location" in kwargs and _is_cuda_device(kwargs["map_location"]):
            kwargs = dict(kwargs)
            kwargs["map_location"] = _STATE["config"].device
        return orig["torch.load"](*args, **kwargs)

    torch.load = _torch_load

    orig["torch.Generator"] = torch.Generator
    orig_gen_cls = orig["torch.Generator"]

    class _PatchedGenerator(orig_gen_cls):  # type: ignore[misc,valid-type]
        def __new__(cls, device: Any = "cpu") -> torch.Generator:
            if _is_cuda_device(device):
                active_cfg: BridgeConfig = _STATE["config"]
                target = "mps" if active_cfg.backend == "mps" else "cpu"
                return orig_gen_cls(target)
            return orig_gen_cls(device)

    torch.Generator = _PatchedGenerator  # type: ignore[assignment,misc]

    # Patch AMP autocast and GradScaler
    orig["torch.amp.autocast"] = torch.amp.autocast
    if hasattr(torch.amp, "GradScaler"):
        orig["torch.amp.GradScaler"] = torch.amp.GradScaler
        orig_gs_cls = orig["torch.amp.GradScaler"]

        class _UnifiedGradScaler(orig_gs_cls):  # type: ignore[misc,valid-type]
            def __new__(cls, device: str = "cuda", *args: Any, **kwargs: Any) -> Any:
                if _is_cuda_device(device):
                    return _GradScalerShim(*args, **kwargs)
                return orig_gs_cls(device, *args, **kwargs)

        torch.amp.GradScaler = _UnifiedGradScaler  # type: ignore[assignment,misc]

    def _amp_autocast(device_type: str = "cuda", *args: Any, **kwargs: Any) -> Any:
        if _is_cuda_device(device_type):
            active_cfg: BridgeConfig = _STATE["config"]
            if active_cfg.backend == "mps":
                return orig["torch.amp.autocast"]("mps", *args, **kwargs)
            return _AutocastShim()
        return orig["torch.amp.autocast"](device_type, *args, **kwargs)

    torch.amp.autocast = _amp_autocast  # type: ignore[assignment]
    if hasattr(torch.cuda, "amp"):
        orig["torch.cuda.amp.autocast"] = torch.cuda.amp.autocast
        orig["torch.cuda.amp.GradScaler"] = torch.cuda.amp.GradScaler
        torch.cuda.amp.autocast = lambda *a, **kw: (
            orig["torch.amp.autocast"]("mps", *a, **kw) if _STATE["config"].backend == "mps" else _AutocastShim()
        )  # type: ignore[assignment]
        torch.cuda.amp.GradScaler = _GradScalerShim  # type: ignore[misc]

    # Patch Adam/AdamW foreach=False on DirectML
    orig["Adam.__init__"] = torch.optim.Adam.__init__
    orig["AdamW.__init__"] = torch.optim.AdamW.__init__
    torch.optim.Adam.__init__ = _wrap_adam_init(orig["Adam.__init__"])  # type: ignore[method-assign]
    torch.optim.AdamW.__init__ = _wrap_adam_init(orig["AdamW.__init__"])  # type: ignore[method-assign]

    def _sync_backend(_dev: Any = None) -> None:
        if _STATE["config"] and _STATE["config"].backend == "mps" and hasattr(torch, "mps"):
            torch.mps.synchronize()

    def _empty_cache_backend() -> None:
        if _STATE["config"] and _STATE["config"].backend == "mps" and hasattr(torch, "mps"):
            torch.mps.empty_cache()

    def _mem_allocated_backend(_dev: Any = 0) -> int:
        if _STATE["config"] and _STATE["config"].backend == "mps" and hasattr(torch, "mps"):
            return int(torch.mps.current_allocated_memory())
        return 0

    def _mem_reserved_backend(_dev: Any = 0) -> int:
        if _STATE["config"] and _STATE["config"].backend == "mps" and hasattr(torch, "mps"):
            return int(torch.mps.driver_allocated_memory())
        return 0

    def _manual_seed_backend(seed: int) -> None:
        # Never call torch.manual_seed() here; PyTorch's manual_seed() calls torch.cuda.manual_seed_all().
        torch.default_generator.manual_seed(seed)
        if _STATE["config"] and _STATE["config"].backend == "mps" and hasattr(torch, "mps"):
            torch.mps.manual_seed(seed)

    # Patch torch.cuda namespace
    cuda_patches: Dict[str, Any] = {
        "is_available": lambda: True,
        "device_count": lambda: 1,
        "current_device": lambda: int(_STATE["current_device"]),
        "set_device": lambda dev: _STATE.__setitem__("current_device", _parse_device_index(dev)),
        "device": _DeviceContext,
        "get_device_name": lambda dev=0: _STATE["config"].reported_gpu_name,
        "get_device_capability": lambda dev=0: (8, 0) if _STATE["config"].backend == "mps" else (7, 5),
        "get_device_properties": lambda dev=0: _DeviceProperties(
            name=_STATE["config"].reported_gpu_name,
            major=8 if _STATE["config"].backend == "mps" else 7,
            minor=0 if _STATE["config"].backend == "mps" else 5,
            total_memory=_STATE["config"].total_memory_bytes,
            multi_processor_count=os.cpu_count() or 24,
        ),
        "mem_get_info": lambda dev=0: get_memory_info(_parse_device_index(dev)),
        "memory_allocated": _mem_allocated_backend,
        "max_memory_allocated": _mem_allocated_backend,
        "memory_reserved": _mem_reserved_backend,
        "max_memory_reserved": _mem_reserved_backend,
        "reset_peak_memory_stats": lambda dev=0: None,
        "empty_cache": _empty_cache_backend,
        "ipc_collect": lambda: None,
        "synchronize": _sync_backend,
        "manual_seed": _manual_seed_backend,
        "manual_seed_all": _manual_seed_backend,
        "is_bf16_supported": lambda including_emulation=True: _STATE["config"].backend == "mps",
        "Stream": _CudaStream,
        "Event": _CudaEvent,
        "stream": lambda s: s if s is not None else _CudaStream(),
        "current_stream": lambda dev=None: _CudaStream(dev),
        "default_stream": lambda dev=None: _CudaStream(dev),
    }
    for attr_name, dtype in _CUDA_TENSOR_TYPES.items():
        cuda_patches[attr_name] = _CudaTensorFactory(dtype)

    for attr_name, replacement in cuda_patches.items():
        if hasattr(torch.cuda, attr_name):
            orig[f"cuda.{attr_name}"] = getattr(torch.cuda, attr_name)
        setattr(torch.cuda, attr_name, replacement)

    _STATE["enabled"] = True


def remove_patches() -> None:
    """Restore all original PyTorch attributes."""
    if not _STATE["enabled"]:
        return

    orig: Dict[str, Any] = _STATE["originals"]
    torch.Tensor.to = orig["Tensor.to"]
    torch.Tensor.cuda = orig["Tensor.cuda"]
    torch.Tensor.type = orig["Tensor.type"]
    torch.nn.Module.to = orig["Module.to"]
    torch.nn.Module.cuda = orig["Module.cuda"]
    torch.load = orig["torch.load"]
    torch.Generator = orig["torch.Generator"]
    torch.amp.autocast = orig["torch.amp.autocast"]
    if "torch.amp.GradScaler" in orig:
        torch.amp.GradScaler = orig["torch.amp.GradScaler"]
    if "torch.cuda.amp.autocast" in orig:
        torch.cuda.amp.autocast = orig["torch.cuda.amp.autocast"]
        torch.cuda.amp.GradScaler = orig["torch.cuda.amp.GradScaler"]

    torch.optim.Adam.__init__ = orig["Adam.__init__"]
    torch.optim.AdamW.__init__ = orig["AdamW.__init__"]

    for fname in _FACTORY_NAMES:
        key = f"torch.{fname}"
        if key in orig:
            setattr(torch, fname, orig[key])

    for key, val in orig.items():
        if key.startswith("cuda."):
            setattr(torch.cuda, key[len("cuda."):], val)

    _STATE["originals"] = {}
    _STATE["config"] = None
    _STATE["enabled"] = False


def get_state() -> Dict[str, Any]:
    """Return a snapshot of CudaBridge's active state."""
    return {
        "enabled": _STATE["enabled"],
        "config": _STATE["config"],
        "current_device": _STATE["current_device"],
    }
