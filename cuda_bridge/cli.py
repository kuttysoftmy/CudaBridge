"""Command-line interface for CudaBridge."""

from __future__ import annotations

import argparse
import os
import site
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Optional

import torch

import cuda_bridge
from cuda_bridge.backend import directml_available, mps_available


def _hook_dir() -> Path:
    return Path(__file__).resolve().parent / "hook"


def _cmd_status(_args: argparse.Namespace) -> int:
    info = cuda_bridge.status()
    print("=== CudaBridge Status ===")
    for k, v in info.items():
        print(f"  {k}: {v}")
    return 0


def _cmd_doctor(_args: argparse.Namespace) -> int:
    print("=== CudaBridge Doctor ===")
    info = cuda_bridge.status()
    for k, v in info.items():
        print(f"  {k}: {v}")

    if directml_available():
        print("\n[OK] DirectML GPU detected. Testing CUDA-bridged model creation & training...")
    elif mps_available():
        print("\n[OK] Apple Metal (MPS) GPU detected. Testing CUDA-bridged model creation & training...")
    else:
        print("\n[WARN] No DirectML/MPS GPU detected; CudaBridge will fall back to CPU.")

    cfg = cuda_bridge.enable()
    assert torch.cuda.is_available(), "torch.cuda.is_available() failed"
    print(f"  torch.cuda.is_available() -> {torch.cuda.is_available()}")
    print(f"  torch.cuda.get_device_name(0) -> {torch.cuda.get_device_name(0)}")
    free_b, total_b = torch.cuda.mem_get_info(0)
    print(f"  torch.cuda.mem_get_info(0) -> free={free_b / 1024**3:.2f} GB, total={total_b / 1024**3:.2f} GB")

    # End-to-end small neural net training using standard CUDA syntax
    model = torch.nn.Sequential(
        torch.nn.Linear(64, 128),
        torch.nn.ReLU(),
        torch.nn.Linear(128, 4),
    ).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randn(32, 64, device="cuda")
    y = torch.randint(0, 4, (32,), device="cuda")

    losses = []
    for _ in range(10):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
        losses.append(loss.item())

    print(
        f"  [OK] CUDA-syntax training check ({cfg.backend}): "
        f"loss {losses[0]:.4f} -> {losses[-1]:.4f}"
    )
    return 0


def _run_bench_workload(device: torch.device, kind: str, steps: int) -> float:
    if kind == "mlp":
        model = torch.nn.Sequential(
            torch.nn.Linear(512, 1024),
            torch.nn.GELU(),
            torch.nn.Linear(1024, 512),
            torch.nn.GELU(),
            torch.nn.Linear(512, 10),
        ).to(device)
        x = torch.randn(128, 512, device=device)
        y = torch.randint(0, 10, (128,), device=device)
    else:
        model = torch.nn.Sequential(
            torch.nn.Conv2d(3, 32, kernel_size=3, padding=1),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(2),
            torch.nn.Conv2d(32, 64, kernel_size=3, padding=1),
            torch.nn.ReLU(),
            torch.nn.AdaptiveAvgPool2d((1, 1)),
            torch.nn.Flatten(),
            torch.nn.Linear(64, 10),
        ).to(device)
        x = torch.randn(32, 3, 64, 64, device=device)
        y = torch.randint(0, 10, (32,), device=device)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, foreach=False)
    # Warmup
    for _ in range(3):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(model(x), y)
        loss.backward()
        opt.step()

    t0 = time.perf_counter()
    for _ in range(steps):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
    # Force completion by reading scalar loss
    _ = loss.item()
    return time.perf_counter() - t0


def _cmd_bench(args: argparse.Namespace) -> int:
    print("=== CudaBridge Benchmark (Training: Forward + Backward + AdamW) ===")
    steps = args.steps
    devices = [("CPU", torch.device("cpu"))]
    if directml_available():
        import torch_directml

        devices.append((f"DirectML ({torch_directml.device_name(0).strip()})", torch_directml.device(0)))
    elif mps_available():
        from cuda_bridge.backend import _darwin_gpu_name

        devices.append((f"Apple Metal MPS ({_darwin_gpu_name()})", torch.device("mps")))

    for kind in ("mlp", "cnn"):
        print(f"\nWorkload: {kind.upper()} ({steps} steps)")
        for label, dev in devices:
            elapsed = _run_bench_workload(dev, kind, steps)
            print(f"  {label:<42} : {elapsed:.3f}s ({steps / elapsed:.1f} steps/s)")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    cmd = list(args.command)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("Error: specify a command to run, e.g. `cuda-bridge run python app.py`", file=sys.stderr)
        return 2

    env = os.environ.copy()
    env["CUDA_BRIDGE"] = "1"
    env["CUDA_BRIDGE_BACKEND"] = args.backend
    env["CUDA_BRIDGE_PYTHON"] = sys.executable
    if args.spoof_nvidia:
        env["CUDA_BRIDGE_SPOOF_NVIDIA"] = "1"

    hook = str(_hook_dir())
    py_dir = str(Path(sys.executable).resolve().parent)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{hook}{os.pathsep}{existing_pp}" if existing_pp else hook
    env["PATH"] = f"{hook}{os.pathsep}{py_dir}{os.pathsep}{env.get('PATH', '')}"
    if sys.platform == "darwin":
        env.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        native_dir = Path(__file__).resolve().parent.parent / "native"
        native_build = native_dir / "build"
        if native_build.is_dir():
            env["CUDA_HOME"] = str(native_dir)
            env["CUDA_PATH"] = str(native_dir)
            existing_dyld = env.get("DYLD_LIBRARY_PATH", "")
            env["DYLD_LIBRARY_PATH"] = f"{native_build}:{existing_dyld}" if existing_dyld else str(native_build)

    # If user typed `python ...`, ensure we invoke the Python interpreter that has cuda_bridge installed
    if cmd[0].lower() in ("python", "python3", "py"):
        cmd[0] = sys.executable

    completed = subprocess.run(cmd, env=env)
    return completed.returncode


def _pth_path() -> Path:
    site_dirs = site.getsitepackages()
    target = Path(site_dirs[-1]) if site_dirs else Path(site.getusersitepackages())
    return target / "cuda_bridge_auto.pth"


def _cmd_install_hook(_args: argparse.Namespace) -> int:
    pth = _pth_path()
    pth.parent.mkdir(parents=True, exist_ok=True)
    hook_code = f"import sys; sys.path.insert(0, {str(_hook_dir())!r}); import sitecustomize"
    pth.write_text(hook_code + "\n", encoding="utf-8")
    print(f"Installed Python hook: {pth}")
    print("Set CUDA_BRIDGE=1 (or use `cuda-bridge run python app.py`) to activate automatically.")
    return 0


def _cmd_uninstall_hook(_args: argparse.Namespace) -> int:
    pth = _pth_path()
    if pth.exists():
        pth.unlink()
        print(f"Removed Python hook: {pth}")
    else:
        print("Hook was not installed.")
    return 0


def _cmd_build_native(_args: argparse.Namespace) -> int:
    if sys.platform != "darwin":
        print("build-native is currently for macOS Apple Silicon (Metal/MPS/Accelerate).")
        return 1
    native_dir = Path(__file__).resolve().parent.parent / "native"
    if not (native_dir / "Makefile").exists():
        print(f"Native shim Makefile not found at {native_dir}", file=sys.stderr)
        return 1
    proc = subprocess.run(["make", "-C", str(native_dir)])
    if proc.returncode == 0:
        print(f"[OK] Built native Metal CUDA shim at {native_dir / 'build' / 'libcudametal.dylib'}")
    return proc.returncode


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="cuda-bridge",
        description="Zero-modification CUDA compatibility shim for Windows DirectML & macOS Apple Silicon.",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_status = sub.add_parser("status", help="Show detected GPU/DirectML/MPS backend info.")
    p_status.set_defaults(func=_cmd_status)

    p_doc = sub.add_parser("doctor", help="Verify CUDA shim and run a small GPU training check.")
    p_doc.set_defaults(func=_cmd_doctor)

    p_bench = sub.add_parser("bench", help="Benchmark GPU (DirectML/MPS) vs CPU training.")
    p_bench.add_argument("--steps", type=int, default=25, help="Training steps per benchmark.")
    p_bench.set_defaults(func=_cmd_bench)

    p_run = sub.add_parser("run", help="Run any Python/AI command with CudaBridge enabled.")
    p_run.add_argument("--backend", choices=("auto", "dml", "mps", "cpu"), default="auto")
    p_run.add_argument("--spoof-nvidia", action="store_true", help="Report a virtual NVIDIA GPU name.")
    p_run.add_argument("command", nargs=argparse.REMAINDER, help="Command to execute.")
    p_run.set_defaults(func=_cmd_run)

    p_native = sub.add_parser("build-native", help="Build macOS Metal/Accelerate C/C++ CUDA shim.")
    p_native.set_defaults(func=_cmd_build_native)

    p_inst = sub.add_parser("install-hook", help="Install optional .pth hook in site-packages.")
    p_inst.set_defaults(func=_cmd_install_hook)

    p_uninst = sub.add_parser("uninstall-hook", help="Remove .pth hook from site-packages.")
    p_uninst.set_defaults(func=_cmd_uninstall_hook)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
