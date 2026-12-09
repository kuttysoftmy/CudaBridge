"""Comprehensive tests for CudaBridge CUDA-to-DirectML/CPU compatibility shim."""

from __future__ import annotations

import os
import subprocess
import sys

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
    assert st["backend"] in ("dml", "cpu")
    assert st["reported_gpu_name"] == cfg.reported_gpu_name

    cuda_bridge.disable()
    assert not cuda_bridge.is_enabled()


def test_cuda_query_apis():
    cuda_bridge.enable(spoof_nvidia=True)
    assert torch.cuda.is_available() is True
    assert torch.cuda.device_count() == 1
    assert "NVIDIA" in torch.cuda.get_device_name(0)
    assert torch.cuda.get_device_capability(0) == (7, 5)
    props = torch.cuda.get_device_properties(0)
    assert props.total_memory > 0
    free_b, total_b = torch.cuda.mem_get_info(0)
    assert total_b >= free_b > 0
    assert torch.cuda.is_bf16_supported() is False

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

    assert t1.device == cfg.device
    assert t2.device == cfg.device
    assert t3.device == cfg.device
    assert t4.device == cfg.device
    assert ((t1 + t2) * t3).shape == (4, 4)

    # bfloat16 downcast safety
    t_bf = torch.ones(2, 2).to(device="cuda", dtype=torch.bfloat16)
    assert t_bf.dtype == torch.float32
    assert t_bf.device == cfg.device


def test_amp_and_training_loop_with_cuda_syntax():
    cfg = cuda_bridge.enable()
    model = torch.nn.Sequential(
        torch.nn.Linear(16, 32),
        torch.nn.ReLU(),
        torch.nn.Linear(32, 4),
    ).cuda()
    assert next(model.parameters()).device == cfg.device

    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    scaler = torch.cuda.amp.GradScaler()

    x = torch.randn(16, 16, device="cuda")
    y = torch.randint(0, 4, (16,), device="cuda")

    losses = []
    for _ in range(15):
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
        "smi = subprocess.check_output(['nvidia-smi', '-L'], text=True, shell=True)\n"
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
