"""Dev sweep: candidate fused kernel correctness + timing vs sep / vendor-empty."""

from __future__ import annotations

import importlib.util
import os
import statistics
import sys
import traceback

import torch


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def ulp(a, b):
    ai = a.view(torch.int16).to(torch.int32)
    bi = b.view(torch.int16).to(torch.int32)
    d = (ai - bi).abs()
    return int((d != 0).sum()), int(d.max()) if d.numel() else 0


def rna(v):
    return torch.sign(v) * torch.floor(torch.abs(v) + 0.5)


def ref_from_y(yb):
    yf = yb.detach().float().cpu()
    s = yf.abs().amax(-1, keepdim=True).clamp_min(1e-10) / 127.0
    q = rna(yf / s).clamp(-128, 127).to(torch.int8)
    return q, s


def main():
    torch.cuda.set_device(0)
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    C = load("cand", os.path.join(here, "src/candidate.py"))
    import sgl_kernel
    from sglang.kernels.ops.quantization.int8_kernel import per_token_quant_int8
    op = torch.ops.sgl_kernel.rms_norm_dynamic_per_token_quant_custom.default

    eps = 1e-20
    N = 5120
    torch.manual_seed(5)
    w = (1.0 + 0.02 * torch.randn((N,), device="cuda", dtype=torch.bfloat16))

    def sep(x):
        y = sgl_kernel.rmsnorm(x, w, eps)
        q, s = per_token_quant_int8(y)
        return q, s, y

    def vendor_empty(x):
        q = torch.empty(x.shape, dtype=torch.int8, device=x.device)
        y = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
        s = torch.empty((x.numel() // x.shape[-1], 1), device=x.device,
                        dtype=torch.float32)
        op(q, y, x, w, s, eps, None, None)
        return q, s, y

    VARIANTS = [
        "single:2:2048:1024:2", "single:2:2048:1024:4",
        "single:2:2048:1024:8", "single:2:2048:1024:16",
        "single:4:1024:1024:4", "single:4:1024:1024:8",
        "single:1:4096:1024:8", "single:8:512:1024:8",
    ]

    # ---- correctness on two shapes
    for M in (176, 2539):
        x = (torch.randn((M, N), device="cuda", dtype=torch.bfloat16) * 1.7)
        qs, ss, ys = sep(x)
        qv, sv, yv = vendor_empty(x)
        print(f"== correctness M={M} ==", flush=True)
        print(f"vendor y vs rmsnorm: {ulp(yv, ys)}  "
              f"vendor q vs sep: {int((qv.to(torch.int16)-qs.to(torch.int16)).abs().ne(0).sum())}",
              flush=True)
        for v in VARIANTS:
            try:
                q, s, y = C.run_variant(x, w, eps, v)
            except Exception as e:
                print(f"{v:28s} FAILED {e!r}", flush=True)
                continue
            rq, rs = ref_from_y(y)
            dq = int((q.cpu().to(torch.int16) - rq.to(torch.int16)).abs().ne(0).sum())
            ds = int((s.cpu() != rs).sum())
            u = ulp(y, ys)
            qd = int((q.to(torch.int16) - qs.to(torch.int16)).abs().ne(0).sum())
            print(f"{v:28s} vs ref: q_mism={dq} s_mism={ds}/{M} | "
                  f"y vs rmsnorm: {u} | q vs sep: {qd}", flush=True)

    # ---- timing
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
        ts = []
        for _ in range(groups):
            a = torch.cuda.Event(enable_timing=True)
            b = torch.cuda.Event(enable_timing=True)
            a.record()
            for _ in range(burst):
                g.replay()
            b.record()
            torch.cuda.synchronize()
            ts.append(a.elapsed_time(b) / (burst * k) * 1000.0)
        return statistics.median(ts)

    for M in (176, 1024, 2539, 16384):
        x = (torch.randn((M, N), device="cuda", dtype=torch.bfloat16) * 1.7)
        k = 4 if M * N >= 4_000_000 else 64
        arms = {"sep": sep, "vendor_empty": vendor_empty}
        for v in VARIANTS:
            arms[v] = (lambda x, v=v: C.run_variant(x, w, eps, v))
        for fn in arms.values():
            for _ in range(6):
                fn(x)
        torch.cuda.synchronize()
        res = {}
        for name, fn in arms.items():
            try:
                g = capture(lambda fn=fn: fn(x), k)
                res[name] = replay_us(g, k)
                del g
            except Exception as e:
                print(f"  {name:28s} CAPTURE/REPLAY FAILED {e!r}", flush=True)
            torch.cuda.empty_cache()
        roof = (M * N * 5 + M * 4) / 1355e9 * 1e6
        best = min((v for kk, v in res.items() if kk not in ("sep",)), default=0)
        print(f"== timing M={M} roof={roof:.2f}us sep={res['sep']:.2f}us ==", flush=True)
        for name, t in sorted(res.items(), key=lambda kv: kv[1]):
            print(f"  {name:28s} {t:9.2f}us  x_vs_sep={res['sep']/t:6.3f} "
                  f"util={100*roof/t:5.1f}%", flush=True)

    print("SWEEP OK")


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
