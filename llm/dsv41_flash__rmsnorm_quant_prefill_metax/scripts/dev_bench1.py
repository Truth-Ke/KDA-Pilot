"""Dev Gate 1 probe: separate pair vs fused-as-wired (zeros_like) vs fused-empty.

Measures CUDA-graph replay device time per call and eager bursts for a few
prefill/decode shapes. Also verifies that the vendor op overwrites every
element of out/out_bf16 (so torch.empty is safe). No formal claims.
"""

from __future__ import annotations

import os
import sys
import traceback

import torch


def main():
    torch.cuda.set_device(0)
    import sgl_kernel
    from sglang.kernels.ops.quantization.int8_kernel import per_token_quant_int8

    eps = 1e-20
    N = 5120
    torch.manual_seed(3)
    w = (1.0 + 0.02 * torch.randn((N,), device="cuda", dtype=torch.bfloat16))

    op = torch.ops.sgl_kernel.rms_norm_dynamic_per_token_quant_custom.default

    def fused_empty(x):
        q = torch.empty(x.shape, dtype=torch.int8, device=x.device)
        y = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
        s = torch.empty((x.numel() // x.shape[-1], 1), device=x.device,
                        dtype=torch.float32)
        op(q, y, x, w, s, eps, None, None)
        return q, y, s

    def fused_wrap(x):
        return sgl_kernel.rms_norm_dynamic_per_token_quant_custom(
            x, w, eps, torch.int8)

    def sep(x):
        y = sgl_kernel.rmsnorm(x, w, eps)
        q, s = per_token_quant_int8(y)
        return q, s, y

    # Full-coverage check: poison outputs, run raw op, compare to wrapper.
    M0 = 176
    x0 = (torch.randn((M0, N), device="cuda", dtype=torch.bfloat16) * 1.7)
    q_ref, y_ref, s_ref = fused_wrap(x0)
    qp = torch.full((M0, N), 85, dtype=torch.int8, device="cuda")
    yp = torch.full((M0, N), float("nan"), dtype=torch.bfloat16, device="cuda")
    sp = torch.full((M0, 1), float("nan"), dtype=torch.float32, device="cuda")
    op(qp, yp, x0, w, sp, eps, None, None)
    print("poison test q equal:", bool(torch.equal(qp, q_ref)),
          "y equal:", bool(torch.equal(yp, y_ref)),
          "s equal:", bool(torch.equal(sp, s_ref)), flush=True)

    import statistics

    def capture(fn, k):
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                fn()
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(k):
                fn()
        torch.cuda.synchronize()
        return g

    def replay_us(g, k, burst=8, groups=7):
        times = []
        for _ in range(groups):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            for _ in range(burst):
                g.replay()
            e.record()
            torch.cuda.synchronize()
            times.append(s.elapsed_time(e) / (burst * k) * 1000.0)
        return statistics.median(times)

    for M in (1, 60, 176, 1024, 2539, 4096, 16384):
        x = (torch.randn((M, N), device="cuda", dtype=torch.bfloat16) * 1.7)
        for name, fn in (("sep", sep), ("fused_wrap", fused_wrap),
                         ("fused_empty", fused_empty)):
            for _ in range(8):
                fn(x)
        torch.cuda.synchronize()
        k = 4 if M * N >= 4_000_000 else 64
        res = {}
        for name, fn in (("sep", sep), ("fused_wrap", fused_wrap),
                         ("fused_empty", fused_empty)):
            g = capture(lambda fn=fn: fn(x), k)
            res[name] = replay_us(g, k)
            del g
            torch.cuda.empty_cache()
        roofline_f = (M * N * 5 + M * 4) / 1355e9 * 1e6
        roofline_s = (M * N * 7 + M * 4) / 1355e9 * 1e6
        print(f"M={M:6d}: sep={res['sep']:8.2f}us (roof {roofline_s:7.2f}) "
              f"fused_wrap={res['fused_wrap']:8.2f}us "
              f"fused_empty={res['fused_empty']:8.2f}us (roof {roofline_f:7.2f}) "
              f"| kernel x_empty={res['sep']/res['fused_empty']:.3f} "
              f"x_wrap={res['sep']/res['fused_wrap']:.3f} "
              f"util_empty={100*roofline_f/res['fused_empty']:.1f}% "
              f"util_wrap={100*roofline_f/res['fused_wrap']:.1f}%", flush=True)

    print("DEVBENCH OK")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
