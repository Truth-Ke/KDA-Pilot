"""mcoplib-0.4.15 official quantization kernels vs the deployed 0.5.22 paths.

Sections
  A. rms_norm_dynamic_per_token_quant (smooth_scale/after_res/after_norm) and
     rms_norm_dynamic_per_token_quant_custom vs sgl_kernel.rmsnorm +
     per_token_quant_int8 / the deployed fused wrapper.
  B. scale_dynamic_quant (official per-token int8) vs per_token_quant_int8.
  C. moe_swiglu_dynamic_quantize vs silu_and_mul + per_token_quant_int8
     (expert ranges, empty experts, tails; 128-expert dspark shapes; the
     384-expert main shape is expected to hit the MAX_LOCAL_EXPERTS check).
  D. output fill semantics (D.2): poison test of the raw fused op for
     vector-aligned and tail N.
Bit-exact counts + kernel-vs-kernel CUDA-graph device time. GPU0 only.
"""

from __future__ import annotations

import importlib.util
import json
import os
import statistics
import sys
import traceback

import torch

EPS = 1e-20
OUTDIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      "runs/run_dev_gate0/mcoplib_audit")


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def qstats(a, b):
    d = (a.cpu().to(torch.int16) - b.cpu().to(torch.int16)).abs()
    n = int((d != 0).sum())
    return {"mismatch": n, "frac": n / d.numel(), "max_level": int(d.max())}


def sstats(a, b):
    af = a.cpu().float().reshape(-1)
    bf = b.cpu().float().reshape(-1)
    diff = (af - bf).abs()
    return {"mismatch": int((diff != 0).sum()),
            "max_rel": float((diff / bf.abs().clamp_min(1e-30)).max()),
            "frac": int((diff != 0).sum()) / diff.numel()}


def ulp(a, b):
    ai = a.cpu().view(torch.int16).to(torch.int32)
    bi = b.cpu().view(torch.int16).to(torch.int32)
    d = (ai - bi).abs()
    return {"mismatch": int((d != 0).sum()), "frac": float((d != 0).float().mean()),
            "max_ulp": int(d.max())}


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


def graph_us(fn, k=4, burst=8, groups=7):
    g = capture(fn, k)
    ts = []
    for _ in range(groups):
        a = torch.cuda.Event(enable_timing=True)
        b = torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(burst):
            g.replay()
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b) / (k * burst) * 1000.0)
    del g
    torch.cuda.empty_cache()
    return statistics.median(ts)


def main():
    torch.cuda.set_device(0)
    os.makedirs(OUTDIR, exist_ok=True)
    import sgl_kernel
    import mcoplib.op as op
    from sglang.kernels.ops.quantization.int8_kernel import per_token_quant_int8

    doc = {"device": torch.cuda.get_device_name(0), "torch": torch.__version__,
           "sglang": "0.5.22-cr1-v1", "mcoplib": "0.4.15+g28d5782", "sections": {}}
    N = 5120

    # ------------------------------------------------------------ A. RMSNorm
    secA = {"shapes": []}
    for M in (176, 2539, 16384):
        torch.manual_seed(1000 + M % 97)
        x = (torch.randn((M, N), device="cuda", dtype=torch.bfloat16) * 1.7)
        w = (1.0 + 0.02 * torch.randn((N,), device="cuda", dtype=torch.bfloat16))
        smooth = torch.ones(N, device="cuda", dtype=torch.bfloat16)

        y = sgl_kernel.rmsnorm(x, w, EPS)
        q_sep, s_sep = per_token_quant_int8(y)
        q_wrap, y_wrap, s_wrap = sgl_kernel.rms_norm_dynamic_per_token_quant_custom(
            x, w, EPS, torch.int8)

        q_c = torch.empty((M, N), device="cuda", dtype=torch.int8)
        s_c = torch.empty((M,), device="cuda", dtype=torch.float32)
        op.rms_norm_dynamic_per_token_quant_custom(q_c, x, w, s_c, EPS, None, None)

        q_sm = torch.empty((M, N), device="cuda", dtype=torch.int8)
        s_sm = torch.empty((M,), device="cuda", dtype=torch.float32)
        ar = torch.empty_like(x)
        an = torch.empty_like(x)
        op.rms_norm_dynamic_per_token_quant(q_sm, x, w, smooth, s_sm, EPS, ar, an, None)

        mean = (x.float() ** 2).mean(-1, keepdim=True)
        ratio = (an.float() / y.float())
        rec = {
            "M": M,
            "official_custom_vs_wrapper": {"q": qstats(q_c, q_wrap),
                                           "scale": sstats(s_c.view(-1), s_wrap.view(-1))},
            "official_custom_vs_deployed_sep": {"q": qstats(q_c, q_sep),
                                                "scale": sstats(s_c.view(-1), s_sep.view(-1))},
            "official_smooth_after_norm_vs_rmsnorm": {
                "ulp": ulp(an, y),
                "ratio_over_mean_median": float((ratio / mean).median()),
                "ratio_over_mean_maxdev": float((ratio / mean - 1).abs().max()),
                "cosine": float(torch.nn.functional.cosine_similarity(
                    an.flatten().float(), y.flatten().float(), dim=0)),
            },
            "official_smooth_q_vs_deployed": {"q": qstats(q_sm, q_sep),
                                              "scale": sstats(s_sm.view(-1), s_sep.view(-1))},
        }
        # timings
        def f_sep():
            yy = sgl_kernel.rmsnorm(x, w, EPS)
            return per_token_quant_int8(yy)

        def f_wrap():
            return sgl_kernel.rms_norm_dynamic_per_token_quant_custom(
                x, w, EPS, torch.int8)

        def f_custom():
            qq = torch.empty((M, N), device="cuda", dtype=torch.int8)
            ss = torch.empty((M,), device="cuda", dtype=torch.float32)
            op.rms_norm_dynamic_per_token_quant_custom(qq, x, w, ss, EPS, None, None)
            return qq, ss

        def f_smooth():
            qq = torch.empty((M, N), device="cuda", dtype=torch.int8)
            ss = torch.empty((M,), device="cuda", dtype=torch.float32)
            aa = torch.empty_like(x)
            nn = torch.empty_like(x)
            op.rms_norm_dynamic_per_token_quant(qq, x, w, smooth, ss, EPS, aa, nn, None)
            return qq, ss

        k = 4 if M * N >= 4_000_000 else 64
        rec["graph_us"] = {"deployed_sep": graph_us(f_sep, k),
                           "deployed_fused_wrapper": graph_us(f_wrap, k),
                           "official_custom": graph_us(f_custom, k),
                           "official_smooth_after_norm": graph_us(f_smooth, k)}
        secA["shapes"].append(rec)
        print("A M=%d official_custom q vs wrapper: %s | smooth after_norm ratio/mean=%.6f cos=%.6f"
              % (M, rec["official_custom_vs_wrapper"]["q"],
                 rec["official_smooth_after_norm_vs_rmsnorm"]["ratio_over_mean_median"],
                 rec["official_smooth_after_norm_vs_rmsnorm"]["cosine"]), flush=True)
        print("A M=%d graph_us %s" % (M, {k2: round(v, 2) for k2, v in rec["graph_us"].items()}),
              flush=True)
        del x, y
        torch.cuda.empty_cache()

    # zero/tiny rows
    xz = torch.zeros((2, N), device="cuda", dtype=torch.bfloat16)
    xz[1, 0] = 1e-6
    w = (1.0 + 0.02 * torch.randn((N,), device="cuda", dtype=torch.bfloat16))
    qz = torch.empty((2, N), device="cuda", dtype=torch.int8)
    sz = torch.empty((2,), device="cuda", dtype=torch.float32)
    op.rms_norm_dynamic_per_token_quant_custom(qz, xz, w, sz, EPS, None, None)
    qw, yw, sw = sgl_kernel.rms_norm_dynamic_per_token_quant_custom(
        xz, w, EPS, torch.int8)
    qs0, ss0 = per_token_quant_int8(sgl_kernel.rmsnorm(xz, w, EPS))
    secA["zero_tiny"] = {"official_custom_scale": sz.tolist(),
                         "deployed_fused_scale": sw.view(-1).tolist(),
                         "deployed_sep_scale": ss0.view(-1).tolist(),
                         "q_nonzero": [int((qz != 0).sum()), int((qw != 0).sum())]}
    doc["sections"]["A_rmsnorm"] = secA
    print("A zero rows:", secA["zero_tiny"], flush=True)

    # --------------------------------------------------- B. per-token quant
    secB = {"shapes": []}
    for N2, M in ((N, 176), (N, 2539), (N, 16384), (288, 2539), (288, 6144)):
        torch.manual_seed(2000 + M)
        t = (torch.randn((M, N2), device="cuda", dtype=torch.bfloat16) * 1.7)
        q_dep, s_dep = per_token_quant_int8(t)
        smooth = torch.ones(N2, device="cuda", dtype=torch.float32)
        q_off, s_off = op.scale_dynamic_quant(t, smooth, torch.int8)
        rec = {"N": N2, "M": M,
               "official_vs_deployed": {"q": qstats(q_off, q_dep),
                                        "scale": sstats(s_off.view(-1), s_dep.view(-1))}}
        k = 4 if M * N2 >= 4_000_000 else 64
        rec["graph_us"] = {
            "deployed_per_token_quant_int8": graph_us(
                lambda: per_token_quant_int8(t), k),
            "official_scale_dynamic_quant": graph_us(
                lambda: op.scale_dynamic_quant(t, smooth, torch.int8), k),
        }
        secB["shapes"].append(rec)
        print("B N=%d M=%d official vs deployed q %s graph %s"
              % (N2, M, rec["official_vs_deployed"]["q"],
                 {k2: round(v, 2) for k2, v in rec["graph_us"].items()}), flush=True)
        del t
        torch.cuda.empty_cache()
    doc["sections"]["B_scale_dynamic_quant"] = secB

    # ------------------------------------------------------- C. moe swiglu
    secC = {"shapes": []}

    def make_moe(T, E, inner, seed, empty_mid=True):
        g = torch.Generator(device="cuda").manual_seed(seed)
        x = (torch.randn((T, 2 * inner), device="cuda", dtype=torch.bfloat16,
                         generator=g) * 1.7)
        smooth = torch.ones((E, inner), device="cuda", dtype=torch.float32)
        counts = torch.zeros((E,), device="cuda", dtype=torch.int32)
        if T >= E:
            base = T // E
            counts[:] = base
            counts[0] += T - base * E  # absorb the remainder
        else:
            counts[:T] = 1
        if empty_mid and E > 4:
            moved = int(counts[1].item() + counts[E - 2].item())
            counts[1] = 0
            counts[E - 2] = 0
            counts[0] += moved
        assert counts.min() >= 0 and counts.max() > 0 and int(counts.sum()) == T
        starts = torch.zeros((E,), device="cuda", dtype=torch.int32)
        starts[1:] = torch.cumsum(counts, 0)[:-1]
        return x, smooth, starts, counts

    def run_official(x, smooth, starts, counts, E, out_dtype=torch.int8):
        T, H2 = x.shape
        y = torch.empty((T, H2 // 2), device="cuda", dtype=out_dtype)
        s = torch.empty((T,), device="cuda", dtype=torch.float32)
        op.moe_swiglu_dynamic_quantize(x, smooth, starts, counts, y, s, E)
        return y, s

    for inner, T, E in ((288, 528, 128), (288, 7617, 128), (512, 2048, 128),
                        (1536, 2048, 128), (288, 1056, 384), (288, 15234, 384)):
        x, smooth, starts, counts = make_moe(T, E, inner, seed=3000 + T)
        try:
            y_o, s_o = run_official(x, smooth, starts, counts, E)
            torch.cuda.synchronize()
            sw = sgl_kernel.silu_and_mul(x)
            q_d, s_d = per_token_quant_int8(sw)
            rec = {"inner": inner, "T": T, "experts": E,
                   "official_vs_deployed_2kernel": {
                       "q": qstats(y_o, q_d),
                       "scale": sstats(s_o.view(-1), s_d.view(-1))}}
            k = 4 if T * inner >= 4_000_000 else 16

            def f_sep(x=x):
                sw = sgl_kernel.silu_and_mul(x)
                return per_token_quant_int8(sw)

            rec["graph_us"] = {
                "deployed_silu_and_mul+quant": graph_us(f_sep, k),
                "official_moe_swiglu_dynamic_quantize": graph_us(
                    lambda: run_official(x, smooth, starts, counts, E), k),
            }
            secC["shapes"].append(rec)
            print("C inner=%d T=%d E=%d q %s graph %s" % (
                inner, T, E, rec["official_vs_deployed_2kernel"]["q"],
                {k2: round(v, 2) for k2, v in rec["graph_us"].items()}), flush=True)
        except Exception as e:  # noqa: BLE001
            msg = repr(e)
            secC["shapes"].append({"inner": inner, "T": T, "experts": E,
                                   "error": msg})
            print("C inner=%d T=%d E=%d FAILED %s" % (inner, T, E, msg[:300]), flush=True)
        del x
        torch.cuda.empty_cache()

    # empty-expert / all-zero-row boundary on a small dspark shape
    x, smooth, starts, counts = make_moe(64, 128, 288, seed=77, empty_mid=False)
    moved = int(counts[3].item())
    counts[3] = 0
    counts[0] += moved
    starts[1:] = torch.cumsum(counts, 0)[:-1]
    assert int(counts.sum()) == 64 and int(counts.min()) == 0
    y_o, s_o = run_official(x, smooth, starts, counts, 128)
    sw = sgl_kernel.silu_and_mul(x)
    q_d, s_d = per_token_quant_int8(sw)
    secC["boundary_empty_expert"] = {"q": qstats(y_o, q_d),
                                     "scale": sstats(s_o.view(-1), s_d.view(-1))}
    doc["sections"]["C_moe_swiglu"] = secC
    print("C boundary empty expert:", secC["boundary_empty_expert"], flush=True)

    # ---------------------------------------------- D. fill/tail semantics
    secD = {"poison": []}
    for N3 in (5120, 5124, 5128, 5136, 5200):
        M3 = 32
        x3 = (torch.randn((M3, N3), device="cuda", dtype=torch.bfloat16) * 1.7)
        w3 = (1.0 + 0.02 * torch.randn((N3,), device="cuda", dtype=torch.bfloat16))
        qp = torch.full((M3, N3), 85, dtype=torch.int8, device="cuda")
        yp = torch.full((M3, N3), float("nan"), dtype=torch.bfloat16, device="cuda")
        sp = torch.full((M3,), float("nan"), dtype=torch.float32, device="cuda")
        try:
            torch.ops.sgl_kernel.rms_norm_dynamic_per_token_quant_custom.default(
                qp, yp, x3, w3, sp, EPS, None, None)
            torch.cuda.synchronize()
            poison_q = int((qp == 85).sum())
            poison_y = int(torch.isnan(yp.float()).sum())
            poison_s = int(torch.isnan(sp).sum())
            q_w, y_w, s_w = sgl_kernel.rms_norm_dynamic_per_token_quant_custom(
                x3, w3, EPS, torch.int8)
            rec = {"N": N3, "poison_q_left": poison_q, "poison_y_left": poison_y,
                   "poison_scale_left": poison_s,
                   "raw_vs_wrapper_q": qstats(qp, q_w)["mismatch"],
                   "raw_vs_wrapper_y": ulp(yp, y_w)["mismatch"]}
        except Exception as e:  # noqa: BLE001
            rec = {"N": N3, "error": repr(e)}
        secD["poison"].append(rec)
        print("D N=%d %s" % (N3, rec), flush=True)
        del x3
        torch.cuda.empty_cache()
    doc["sections"]["D_fill_tail"] = secD

    path = os.path.join(OUTDIR, "mcoplib_audit.json")
    with open(path, "w") as f:
        json.dump(doc, f, indent=2)
    print("AUDIT OK ->", path, flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
