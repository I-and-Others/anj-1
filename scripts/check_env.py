"""Verify Python, PyTorch, CUDA, BF16 support, and matmul throughput."""

from __future__ import annotations

import platform
import time

import torch


def check_environment() -> dict[str, object]:
    info: dict[str, object] = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "bf16_supported": False,
    }

    print(f"Python:         {info['python']}")
    print(f"PyTorch:        {info['torch']}")
    print(f"CUDA available: {info['cuda_available']}")
    print(f"CUDA version:   {info['cuda_version']}")

    if not torch.cuda.is_available():
        print("WARNING: CUDA is not available. Running CPU-only.")
        return info

    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    vram_gb = props.total_memory / (1024**3)
    bf16_ok = torch.cuda.is_bf16_supported()

    info.update(
        {
            "device_name": props.name,
            "vram_gb": round(vram_gb, 2),
            "compute_capability": f"{props.major}.{props.minor}",
            "bf16_supported": bf16_ok,
        }
    )

    print(f"GPU:            {props.name}")
    print(f"VRAM:           {vram_gb:.2f} GB")
    print(f"CC:             {props.major}.{props.minor}")
    print(f"BF16 supported: {bf16_ok}")

    # Quick BF16 matmul throughput check
    dtype = torch.bfloat16 if bf16_ok else torch.float16
    n = 4096
    a = torch.randn(n, n, device=device, dtype=dtype)
    b = torch.randn(n, n, device=device, dtype=dtype)

    for _ in range(5):
        _ = a @ b
    torch.cuda.synchronize()

    iters = 20
    start = time.perf_counter()
    for _ in range(iters):
        _ = a @ b
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    flops = 2.0 * (n**3) * iters
    tflops = (flops / elapsed) / 1e12
    info["matmul_tflops"] = round(tflops, 2)
    info["matmul_dtype"] = str(dtype)

    print(f"Matmul ({dtype}, {n}x{n}): {tflops:.2f} TFLOPS")
    return info


if __name__ == "__main__":
    check_environment()
