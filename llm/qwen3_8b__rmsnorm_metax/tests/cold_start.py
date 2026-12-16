"""Cold-start measurement: first-call JIT compile + load + launch, then warm.

Run with a FRESH task-local Triton cache directory so the compile is real:

    TRITON_CACHE_DIR=/tmp/kda-metax/triton_cache_cold_poc1v2 \
        /opt/conda/bin/python tests/cold_start.py

Diagnostic only; the formal benchmark excludes JIT.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import torch

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from solution.rmsnorm_mctriton import rmsnorm_candidate  # noqa: E402

DEV = "cuda:0"
N = 4096


def main():
    torch.cuda.set_device(DEV)
    torch.set_grad_enabled(False)
    print("TRITON_CACHE_DIR =", os.environ.get("TRITON_CACHE_DIR", "<default>"))
    gen = torch.Generator(device=DEV).manual_seed(9)
    x = torch.randn(1, N, device=DEV, dtype=torch.bfloat16, generator=gen)
    w = torch.randn(N, device=DEV, dtype=torch.bfloat16, generator=gen)
    out = torch.empty_like(x)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    rmsnorm_candidate(x, w, 1e-6, out)
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    print(f"cold first call (JIT compile + module load + launch): {t1 - t0:.3f} s")

    t0 = time.perf_counter()
    for _ in range(2000):
        rmsnorm_candidate(x, w, 1e-6, out)
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    print(f"warm 2000 calls: {(t1 - t0) * 1e6 / 2000:.3f} us/call (wall incl. sync amortized)")
    print("out[0,:4] =", out[0, :4].tolist())


if __name__ == "__main__":
    main()
