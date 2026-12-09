# CudaBridge

**Zero-modification CUDA-to-DirectML compatibility shim for Windows GPUs (Intel UHD / Iris Xe / AMD Radeon).**

Many open-source AI repositories on GitHub hardcode `torch.cuda.is_available()`, `.cuda()`, `.to("cuda")`, `torch.amp.autocast("cuda")`, `pynvml`, or `nvidia-smi` — causing apps and small training scripts to crash or lock out Windows laptops that only have an integrated GPU (e.g., Intel UHD Graphics 620) or a disabled/absent NVIDIA GPU.

**CudaBridge** intercepts those CUDA calls cleanly in pure Python and routes tensor compute + autograd training to Microsoft's **DirectML (`torch-directml`)** backend (with an optional `--backend cpu` mode).

> **Honest Scope & Limitations:**
> - CudaBridge **cannot** emulate proprietary NVIDIA hardware features (CUDA C++ kernels, Triton, `bitsandbytes`, `flash-attn`, NVENC, or DLSS).
> - On integrated GPUs like **Intel UHD Graphics 620** (shared system RAM), small MLPs/CNNs train and offload CPU cleanly, while heavy modern LLMs/diffusion models remain bandwidth-limited by the iGPU hardware.
> - `bfloat16` tensors and `torch.amp.autocast("cuda")` are safely downcast/guarded to `float32` because DirectML on older iGPUs does not support `bf16`.

## Features

- **Zero-Code-Edit Launcher (`cuda-bridge run`)**: Uses `PYTHONPATH` + `sitecustomize.py` so existing GitHub repos run unmodified.
- **Full `torch.cuda` Compatibility Layer**: Redirects `is_available()`, `device_count()`, `get_device_name()`, `get_device_properties()`, `mem_get_info()`, `Stream`, `Event`, `FloatTensor`, `.cuda()`, `.to("cuda")`, `torch.zeros(..., device="cuda")`, `torch.load(..., map_location="cuda")`, and `GradScaler` / `autocast`.
- **5x Faster DirectML Optimizer Patch**: Automatically sets `foreach=False` on `Adam` / `AdamW` when targeting DirectML to avoid PyTorch's slow `aten::lerp.Scalar_out` CPU fallback.
- **CLI & Telemetry Shims**: Includes `pynvml` and `nvidia-smi` (`-L`, `--query-gpu=...`) shims so subprocess GPU checks don't crash.
- **Built-in Diagnostics & Benchmark**: `cuda-bridge doctor` and `cuda-bridge bench` compare DirectML GPU vs CPU training on your actual hardware.

## Installation

Requires **Python 3.10–3.12** on Windows 10/11:

```powershell
pip install torch-directml
pip install -e .
```

## Quick Usage

### 1. Check Hardware & Run Training Sanity Check
```powershell
cuda-bridge doctor
```

### 2. Run Any GitHub AI Script Without Editing Code
```powershell
# Route CUDA calls to your Intel/AMD GPU via DirectML:
cuda-bridge run python app.py

# Spoof an NVIDIA GPU name if an app checks `"NVIDIA" in torch.cuda.get_device_name(0)`:
cuda-bridge run --spoof-nvidia python app.py

# Force safe CPU bypass mode (for models where CPU outperforms iGPU):
cuda-bridge run --backend cpu python app.py
```

### 3. Or Enable Programmatically in Python
```python
import cuda_bridge
cuda_bridge.enable()

import torch
model = torch.nn.Linear(128, 10).cuda()
x = torch.randn(32, 128, device="cuda")
print(model(x).device)  # privateuseone:0 (DirectML GPU)
```

### 4. Benchmark DirectML GPU vs CPU
```powershell
cuda-bridge bench --steps 25
```

## License

MIT — see [LICENSE](LICENSE).
