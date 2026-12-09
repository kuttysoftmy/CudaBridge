# CudaBridge

**Zero-modification CUDA compatibility shim for Windows (DirectML) and macOS Apple Silicon (Metal / MPS + native CUDA/cuBLAS shim).**

Many open-source AI repositories on GitHub hardcode `torch.cuda.is_available()`, `.cuda()`, `.to("cuda")`, `torch.amp.autocast("cuda")`, `pynvml`, `nvidia-smi`, or native CUDA/cuBLAS headers — causing apps and small training scripts to crash on Windows laptops with Intel/AMD GPUs or Apple Silicon Macs.

**CudaBridge** intercepts those CUDA calls cleanly and routes compute to:
- **Windows**: Microsoft **DirectML (`torch-directml`)** for Intel UHD / Iris Xe / AMD Radeon GPUs (plus `--backend cpu`).
- **macOS (Apple Silicon)**: Apple **Metal Performance Shaders (`mps`)** for PyTorch, plus an optional native C/C++ shim (`libcudametal.dylib` + `nvcc`) routing `cudaMalloc`/`cudaMemcpy`/`cublasSgemm`/`cuLaunchKernel` to **Metal (`MPSMatrixMultiplication`)** and **Apple Accelerate**.

> **Honest Scope & Limitations (No Hype / No Binary Magic):**
> - CudaBridge **cannot** emulate proprietary closed-source NVIDIA PTX/SASS binary kernels (prebuilt `flash-attn`, `bitsandbytes` CUDA binaries, `triton` SASS kernels, NVENC, or DLSS).
> - On Windows integrated GPUs (e.g., **Intel UHD Graphics 620**), small MLPs/CNNs train and offload cleanly, while large models remain bandwidth-limited by iGPU hardware; `bfloat16` is safely downcast to `float32` on DirectML.
> - On macOS Apple Silicon, native C/C++ CUDA compilation (`nvcc`) supports CUDA Runtime/Driver/cuBLAS/NVML APIs and Metal Shading Language (MSL) kernels via `cuModuleLoadData` — not arbitrary `.cu` device PTX assembly.

## Features

- **Zero-Code-Edit Launcher (`cuda-bridge run`)**: Injects `PYTHONPATH` + `sitecustomize.py` + `nvidia-smi` (and `nvcc` / `DYLD_LIBRARY_PATH` on macOS) so existing repos run unmodified.
- **Full `torch.cuda` Compatibility Layer**: Redirects `is_available()`, `device_count()`, `get_device_name()`, `get_device_properties()`, `mem_get_info()`, `Stream`, `Event`, `FloatTensor`, `.cuda()`, `.to("cuda")`, `torch.zeros(..., device="cuda")`, `torch.load(..., map_location="cuda")`, `manual_seed`, and `GradScaler` / `autocast`.
- **5x Faster DirectML Optimizer Patch**: Automatically sets `foreach=False` on `Adam` / `AdamW` when targeting DirectML to avoid PyTorch's slow `aten::lerp.Scalar_out` CPU fallback.
- **Native macOS CUDA/cuBLAS/NVML Shim (`native/`)**: Builds `libcudametal.dylib` (`libcuda.dylib`, `libcudart.dylib`, `libcublas.dylib`, `libnvidia-ml.dylib`) + `nvcc` wrapper backed by Metal `MTLBuffer`, `MPSMatrixMultiplication`, and Apple Accelerate.
- **CLI & Telemetry Shims**: Includes `pynvml` and `nvidia-smi` (`-L`, `--query-gpu=...`) shims so subprocess GPU checks work cleanly.
- **Built-in Diagnostics & Benchmark**: `cuda-bridge doctor` and `cuda-bridge bench` test and benchmark GPU vs CPU training on your hardware.

## Installation

### Windows (Intel / AMD GPUs)
```powershell
pip install torch-directml
pip install -e .
```

### macOS (Apple Silicon M1–M4)
```bash
pip install -e .
# Optional: build native C/C++ Metal CUDA/cuBLAS/nvcc shim
cuda-bridge build-native
```

## Quick Usage

### 1. Check Hardware & Run Training Sanity Check
```bash
cuda-bridge doctor
```

### 2. Run Any GitHub AI Script Without Editing Code
```bash
# Auto-selects DirectML on Windows or Metal MPS on Apple Silicon:
cuda-bridge run python app.py

# Spoof an NVIDIA GPU name if an app checks `"NVIDIA" in torch.cuda.get_device_name(0)`:
cuda-bridge run --spoof-nvidia python app.py

# Force a specific backend (dml, mps, or cpu):
cuda-bridge run --backend mps python app.py
```

### 3. Or Enable Programmatically in Python
```python
import cuda_bridge
cuda_bridge.enable()

import torch
model = torch.nn.Linear(128, 10).cuda()
x = torch.randn(32, 128, device="cuda")
print(model(x).device)  # privateuseone:0 (Windows DirectML) or mps:0 (Apple Silicon)
```

### 4. Benchmark GPU vs CPU Training
```bash
cuda-bridge bench --steps 25
```

### 5. Compile & Run Native CUDA + cuBLAS on macOS
```bash
cuda-bridge build-native
./native/bin/nvcc -O2 -arch=sm_89 native/examples/native_cuda_matmul.cu -o native/build/native_cuda_matmul
./native/build/native_cuda_matmul
```

## License

MIT — see [LICENSE](LICENSE).
