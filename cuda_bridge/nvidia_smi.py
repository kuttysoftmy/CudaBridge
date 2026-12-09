"""nvidia-smi CLI compatibility shim for subprocess-based GPU checks."""

from __future__ import annotations

import argparse
import sys
from typing import List

from cuda_bridge.backend import detect_config, get_memory_info


def _format_query_value(field: str, gpu_name: str, total_mb: int, free_mb: int, used_mb: int, nounits: bool) -> str:
    """Map an nvidia-smi --query-gpu field name to its bridged value."""
    key = field.strip().lower()
    mib = "" if nounits else " MiB"
    pct = "" if nounits else " %"
    mapping = {
        "index": "0",
        "name": gpu_name,
        "gpu_name": gpu_name,
        "uuid": "GPU-CUDABRIDGE-0000-0000-000000000000",
        "driver_version": "550.54.14",
        "memory.total": f"{total_mb}{mib}",
        "memory.free": f"{free_mb}{mib}",
        "memory.used": f"{used_mb}{mib}",
        "utilization.gpu": f"0{pct}",
        "utilization.memory": f"0{pct}",
        "temperature.gpu": "50",
        "pstate": "P0",
        "compute_cap": "7.5",
    }
    return mapping.get(key, "N/A")


def main(argv: List[str] | None = None) -> int:
    """Entry point emulating common nvidia-smi invocations."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("-L", "--list-gpus", action="store_true")
    parser.add_argument("--query-gpu", type=str, default="")
    parser.add_argument("--format", type=str, default="")
    parser.add_argument("-i", "--id", type=int, default=0)
    args, _unknown = parser.parse_known_args(argv)

    cfg = detect_config()
    free_b, total_b = get_memory_info(0)
    total_mb = total_b // (1024 * 1024)
    free_mb = free_b // (1024 * 1024)
    used_mb = max(0, total_mb - free_mb)

    if args.list_gpus:
        print(f"GPU 0: {cfg.reported_gpu_name} (UUID: GPU-CUDABRIDGE-0000-0000-000000000000)")
        return 0

    if args.query_gpu:
        fields = [f.strip() for f in args.query_gpu.split(",") if f.strip()]
        fmt_flags = {f.strip().lower() for f in args.format.split(",") if f.strip()}
        noheader = "noheader" in fmt_flags
        nounits = "nounits" in fmt_flags

        if not noheader:
            print(", ".join(fields))
        values = [
            _format_query_value(f, cfg.reported_gpu_name, total_mb, free_mb, used_mb, nounits)
            for f in fields
        ]
        print(", ".join(values))
        return 0

    print("+-----------------------------------------------------------------------------------------+")
    print("| CudaBridge nvidia-smi shim            Driver Version: 550.54.14    CUDA Version: 12.4   |")
    print("+-----------------------------------------+------------------------+----------------------+")
    print(f"| 0  {cfg.reported_gpu_name[:36]:<36} | On                     | 00000000:00:02.0 Off |")
    print(f"| N/A   50C    P0              N/A /  N/A | {used_mb:>6d}MiB / {total_mb:>6d}MiB |      0%      Default |")
    print("+-----------------------------------------+------------------------+----------------------+")
    return 0


if __name__ == "__main__":
    sys.exit(main())
