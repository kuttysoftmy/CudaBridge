@echo off
if defined CUDA_BRIDGE_PYTHON (
  "%CUDA_BRIDGE_PYTHON%" -m cuda_bridge.nvidia_smi %*
) else (
  python -m cuda_bridge.nvidia_smi %*
)
