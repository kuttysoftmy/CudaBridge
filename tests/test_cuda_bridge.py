"""Comprehensive tests for CudaBridge cross-platform CUDA compatibility shim."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
import torch

import cuda_bridge
from cuda_bridge import nvml_shim, nvidia_smi


@pytest.fixture(autouse=True)
def _reset_bridge():
    yield
    cuda_bridge.disable()


def test_enable_disable_and_status():
    assert not cuda_bridge.is_enabled()
    cfg = cuda_bridge.enable()
    assert cuda_bridge.is_enabled()
    st = cuda_bridge.status()
    assert st["enabled"] is True
    assert st["backend"] in ("dml", "mps", "cpu")
    assert st["reported_gpu_name"] == cfg.reported_gpu_name

    cuda_bridge.disable()
    assert not cuda_bridge.is_enabled()


def test_cuda_query_apis():
    cfg = cuda_bridge.enable(spoof_nvidia=True)
    assert torch.cuda.is_available() is True
    assert torch.cuda.device_count() == 1
    assert "NVIDIA" in torch.cuda.get_device_name(0)
    expected_cap = (8, 0) if cfg.backend == "mps" else (7, 5)
    assert torch.cuda.get_device_capability(0) == expected_cap
    props = torch.cuda.get_device_properties(0)
    assert props.total_memory > 0
    free_b, total_b = torch.cuda.mem_get_info(0)
    assert total_b >= free_b > 0
    assert torch.cuda.is_bf16_supported() is (cfg.backend == "mps")

    # Regression check: manual_seed must not recurse into torch.manual_seed
    torch.cuda.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    # Regression check: Generator must remain a type supporting `|` union annotations
    _ = torch.Generator("cuda")
    assert isinstance(torch.Generator | None, object)

    torch.cuda.set_device(0)
    assert torch.cuda.current_device() == 0
    with torch.cuda.device(0):
        assert torch.cuda.current_device() == 0

    s = torch.cuda.Stream()
    ev1 = torch.cuda.Event(enable_timing=True)
    ev2 = torch.cuda.Event(enable_timing=True)
    ev1.record(s)
    ev2.record(s)
    assert ev1.elapsed_time(ev2) >= 0.0


def test_tensor_and_module_redirection():
    cfg = cuda_bridge.enable()
    t1 = torch.zeros(4, 4, device="cuda")
    t2 = torch.randn(4, 4).cuda()
    t3 = torch.ones(4, 4).to(torch.device("cuda:0"))
    t4 = torch.cuda.FloatTensor(4, 4)
    t5 = torch.randperm(8, device="cuda")

    assert t1.device.type == cfg.device.type
    assert t2.device.type == cfg.device.type
    assert t3.device.type == cfg.device.type
    assert t4.device.type == cfg.device.type
    assert t5.device.type == cfg.device.type
    assert ((t1 + t2) * t3).shape == (4, 4)

    # bfloat16 downcast safety when downcast_bf16=True (DirectML/CPU)
    t_bf = torch.ones(2, 2).to(device="cuda", dtype=torch.bfloat16)
    expected_dtype = torch.float32 if cfg.downcast_bf16 else torch.bfloat16
    assert t_bf.dtype == expected_dtype
    assert t_bf.device.type == cfg.device.type


def test_amp_and_training_loop_with_cuda_syntax():
    cfg = cuda_bridge.enable()
    model = torch.nn.Sequential(
        torch.nn.Linear(16, 32),
        torch.nn.ReLU(),
        torch.nn.Linear(32, 4),
    ).cuda()
    assert next(model.parameters()).device.type == cfg.device.type

    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    scaler = torch.cuda.amp.GradScaler()

    x = torch.randn(32, 16, device="cuda")
    y = torch.randint(0, 4, (32,), device="cuda")

    losses = []
    for _ in range(20):
        opt.zero_grad()
        with torch.amp.autocast("cuda"):
            out = model(x)
            loss = torch.nn.functional.cross_entropy(out, y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        losses.append(loss.item())

    assert losses[-1] < losses[0]


def test_pynvml_and_nvidia_smi_shims(capsys):
    nvml_shim.nvmlInit()
    assert nvml_shim.nvmlDeviceGetCount() == 1
    h = nvml_shim.nvmlDeviceGetHandleByIndex(0)
    assert isinstance(nvml_shim.nvmlDeviceGetName(h), str)
    mem = nvml_shim.nvmlDeviceGetMemoryInfo(h)
    assert mem.total >= mem.free > 0
    nvml_shim.nvmlShutdown()

    rc = nvidia_smi.main(["--query-gpu=index,name,memory.total", "--format=csv,noheader,nounits"])
    assert rc == 0
    out = capsys.readouterr().out.strip()
    assert out.startswith("0, ")


def test_zero_modification_cli_run():
    script = (
        "import subprocess, torch, pynvml\n"
        "assert torch.cuda.is_available()\n"
        "m = torch.nn.Linear(8, 2).cuda()\n"
        "y = m(torch.randn(4, 8, device='cuda'))\n"
        "assert y.shape == (4, 2)\n"
        "pynvml.nvmlInit()\n"
        "assert pynvml.nvmlDeviceGetCount() == 1\n"
        "smi = subprocess.check_output('nvidia-smi -L', text=True, shell=True)\n"
        "assert 'GPU 0:' in smi\n"
        "print('ZERO_MOD_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-m", "cuda_bridge.cli", "run", "--spoof-nvidia", sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=os.environ.copy(),
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert "ZERO_MOD_OK" in proc.stdout


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Metal native shim test")
def test_macos_native_nvcc_and_cublas():
    repo_root = Path(__file__).resolve().parent.parent
    native_dir = repo_root / "native"
    subprocess.run(["make", "-C", str(native_dir)], check=True)
    with tempfile.TemporaryDirectory() as tmp:
        out_bin = Path(tmp) / "native_cuda_matmul"
        comp = subprocess.run(
            [
                str(native_dir / "bin" / "nvcc"),
                "-O2",
                "-arch=sm_89",
                str(native_dir / "examples" / "native_cuda_matmul.cu"),
                "-o",
                str(out_bin),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        assert comp.stderr.strip() == ""
        run = subprocess.run([str(out_bin)], capture_output=True, text=True, check=True)
        assert "ALL NATIVE CUDA TESTS PASSED!" in run.stdout
