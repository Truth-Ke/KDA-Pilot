#!/usr/bin/env python3
"""Measure the C500 two-read/two-write bf16 traffic envelope.

The fused-add RMSNorm contract moves four tensor volumes per call: read x,
read residual, write residual, write x. A trivial mcTriton kernel with the
same traffic (and no reduction) bounds how fast ANY implementation of this
contract can run on this chip. It anchors the prefill result: the candidate
should be close to this envelope, while the deployed AOT baseline is far
below it.

This is a diagnostic, not the formal benchmark; it uses the same physical GPU
and records event + wall latency and effective bandwidth.

    python tests/bench_envelope.py [--device cuda:0] [--m 721,8192]
"""

from __future__ import annotations

import argparse
import json
import time

import torch
import triton
import triton.language as tl


@triton.jit
def _copy2_kernel(X, R, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    x = tl.load(X + row * N + cols)
    r = tl.load(R + row * N + cols)
    tl.store(R + row * N + cols, x + r)
    tl.store(X + row * N + cols, x - r)


def _time_call(fn, inner: int) -> tuple[float, float]:
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    wall_start = time.perf_counter()
    start.record()
    for _ in range(inner):
        fn()
    end.record()
    torch.cuda.synchronize()
    wall = (time.perf_counter() - wall_start) * 1e6 / inner
    return start.elapsed_time(end) * 1e3 / inner, wall


def measure(M: int, N: int, inner: int) -> dict:
    x = torch.randn(M, N, device="cuda", dtype=torch.bfloat16)
    r = torch.randn(M, N, device="cuda", dtype=torch.bfloat16)
    block = triton.next_power_of_2(N)
    kernel = _copy2_kernel[(M,)](x, r, N, BLOCK=block, num_warps=4)
    for _ in range(10):
        _copy2_kernel[(M,)](x, r, N, BLOCK=block, num_warps=4)
    torch.cuda.synchronize()

    raw_stream = torch._C._cuda_getCurrentRawStream(0)

    def launch():
        kernel.run(
            M, 1, 1, raw_stream, kernel.function, kernel.packed_metadata,
            None, None, None, x, r, N, block,
        )

    event_us, wall_us = _time_call(launch, inner)
    moved_bytes = 4 * M * N * 2
    return {
        "M": M,
        "N": N,
        "inner": inner,
        "event_us": event_us,
        "wall_us": wall_us,
        "moved_bytes": moved_bytes,
        "event_tb_s": moved_bytes / (event_us * 1e-6) / 1e12 if event_us > 0 else None,
        "wall_tb_s": moved_bytes / (wall_us * 1e-6) / 1e12 if wall_us > 0 else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--m", default="721,8192")
    parser.add_argument("--json", default=None)
    args = parser.parse_args()
    torch.cuda.set_device(torch.device(args.device))
    torch.set_grad_enabled(False)
    rows = []
    for m in [int(v) for v in args.m.split(",") if v.strip()]:
        inner = 32 if m <= 1024 else 8
        row = measure(m, 4096, inner)
        rows.append(row)
        print(f"M={row['M']:<6} event={row['event_us']:8.2f}us wall={row['wall_us']:8.2f}us "
              f"event_bw={row['event_tb_s']:.3f}TB/s wall_bw={row['wall_tb_s']:.3f}TB/s")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(rows, handle, indent=2)
            handle.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
