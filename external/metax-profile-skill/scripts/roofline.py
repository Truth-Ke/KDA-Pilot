#!/usr/bin/env python3
"""Measure a device-to-device copy reference and compare logical traffic rates.

Use a matching access pattern and working set when testing a bandwidth limit.
The copy counts both reads and writes.

    # just the roofline
    python roofline.py

    # roofline + what fraction a decode GEMM achieves
    python roofline.py --kernel-bytes-gb 0.1 --kernel-us 80

    # or derive bytes for a decode GEMM: weight matrix N*K*2 bytes
    python roofline.py --gemm-n 4096 --gemm-k 12288 --kernel-us 72.1
"""

from __future__ import annotations

import argparse
import os
import statistics
import time

import torch

from clock_watch import read_clock, selected_gpu


def copy_roofline(mib: int = 256, trials: int = 5, gpu: int = 0, warmup_seconds: float = 1.0) -> float:
    n = mib * 1024 * 1024 // 4
    a = torch.empty(n, dtype=torch.float32, device="cuda")
    b = torch.empty_like(a)

    before = read_clock(gpu)
    deadline = time.monotonic() + warmup_seconds
    while time.monotonic() < deadline:
        for _ in range(16):
            b.copy_(a)
        torch.cuda.synchronize()

    samples = []
    for _ in range(trials):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        b.copy_(a)
        e.record()
        e.synchronize()
        samples.append(s.elapsed_time(e) / 1000.0)

    moved = a.numel() * a.element_size() * 2           # read + write
    print(f"XCORE MHz before warmup={before} after trials={read_clock(gpu)}")
    print(f"median copy rate: {moved / statistics.median(samples) / 1e9:.1f} GB/s")
    return moved / min(samples) / 1e9


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mib", type=int, default=256, help="copy size")
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--warmup-seconds", type=float, default=1.0)
    ap.add_argument("--gpu", type=int, default=selected_gpu(), help="physical card")
    ap.add_argument("--kernel-bytes-gb", type=float, default=None,
                    help="bytes the kernel must move, in GB")
    ap.add_argument("--kernel-us", type=float, default=None, help="measured kernel time")
    ap.add_argument("--gemm-n", type=int, default=None, help="derive bytes from N*K*2")
    ap.add_argument("--gemm-k", type=int, default=None)
    args = ap.parse_args()

    if args.mib <= 0 or args.trials <= 0 or args.warmup_seconds < 0:
        ap.error("use positive MiB and trials, and nonnegative warmup seconds")
    for key in ("CUDA_VISIBLE_DEVICES", "MACA_VISIBLE_DEVICES"):
        if os.environ.setdefault(key, str(args.gpu)) != str(args.gpu):
            ap.error(f"{key} must select physical GPU {args.gpu}")
    gbps = copy_roofline(args.mib, args.trials, args.gpu, args.warmup_seconds)
    print(f"copy reference: {gbps:.1f} GB/s  ({args.mib} MiB device-to-device, best of {args.trials})")
    print("Copy counts read + write. Compare like traffic and working sets before inferring a limit.")

    gb = args.kernel_bytes_gb
    if gb is None and args.gemm_n and args.gemm_k:
        gb = args.gemm_n * args.gemm_k * 2 / 1e9
        print(f"derived from N={args.gemm_n} K={args.gemm_k} bf16: {gb:.4f} GB moved")

    if gb is not None and args.kernel_us:
        achieved = gb / (args.kernel_us / 1e6)
        print(f"kernel: {gb:.4f} GB in {args.kernel_us} us -> {achieved:.1f} GB/s "
              f"({achieved / gbps * 100:.1f}% of copy reference)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
