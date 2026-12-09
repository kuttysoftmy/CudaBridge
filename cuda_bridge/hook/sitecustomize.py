"""Auto-loaded by Python when PYTHONPATH includes cuda_bridge/hook.

Uses pure stdlib only so `torch` is never imported prematurely during site.py.
"""

import importlib.abc
import importlib.util
import os
import sys


class _PostImportLoader(importlib.abc.Loader):
    def __init__(self, orig_loader):
        self._orig = orig_loader

    def create_module(self, spec):
        if hasattr(self._orig, "create_module"):
            return self._orig.create_module(spec)
        return None

    def exec_module(self, module):
        self._orig.exec_module(module)
        if os.environ.get("CUDA_BRIDGE", "0").strip() in ("1", "true", "yes"):
            try:
                import cuda_bridge

                cuda_bridge.enable()
            except Exception as exc:
                if os.environ.get("CUDA_BRIDGE_DEBUG", "0") == "1":
                    print(f"[CudaBridge] Auto-enable warning: {exc}")


class _TorchMetaFinder(importlib.abc.MetaPathFinder):
    def __init__(self):
        self._in_find = False

    def find_spec(self, fullname, path, target=None):
        if fullname != "torch" or self._in_find:
            return None
        self._in_find = True
        try:
            spec = importlib.util.find_spec("torch")
            if spec is not None and spec.loader is not None:
                spec.loader = _PostImportLoader(spec.loader)
            return spec
        finally:
            self._in_find = False


if os.environ.get("CUDA_BRIDGE", "0").strip() in ("1", "true", "yes"):
    if not any(isinstance(f, _TorchMetaFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _TorchMetaFinder())
