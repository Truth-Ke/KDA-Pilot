"""Gate 0 dev probe: fused rms_norm_dynamic_per_token_quant_custom vs deployed
separate path (sgl_kernel.rmsnorm + per_token_quant_int8).

Reads only; prints evidence. Writes a torch-profiler chrome trace for kernel
identity. No performance claims.
"""

from __future__ import annotations

import json
import os
import sys
import traceback

import torch


def ulp_stats(a: torch.Tensor, b: torch.Tensor):
    ai = a.view(torch.int16).to(torch.int32)
    bi = b.view(torch.int16).to(torch.int32)
    d = (ai - bi).abs()
    return {
        "bitwise_mismatch": int((d != 0).sum().item()),
        "max_ulp": int(d.max().item()) if d.numel() else 0,
        "p50_ulp": float(d.float().median().item()) if d.numel() else 0.0,
        "p99_ulp": float(d.float().quantile(0.99).item()) if d.numel() else 0.0,
    }


def round_half_away(v: torch.Tensor) -> torch.Tensor:
    return torch.sign(v) * torch.floor(torch.abs(v) + 0.5)


def quant_from_bf16(y: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    q = round_half_away(y.float() / s)
    return q.clamp(-128, 127).to(torch.int8)


def main():
    torch.cuda.set_device(0)
    dev = torch.cuda.get_device_properties(0)
    print("device", dev.name, "APs", getattr(dev, "multi_processor_count", "?"), flush=True)
    print("torch", torch.__version__, flush=True)

    import sgl_kernel
    from sglang.kernels.ops.quantization.int8_kernel import per_token_quant_int8

    print("sgl_kernel", sgl_kernel.__file__, flush=True)
    print("rmsnorm obj", sgl_kernel.rmsnorm, flush=True)
    print("fused wrapper", sgl_kernel.rms_norm_dynamic_per_token_quant_custom, flush=True)
    print("p2q", per_token_quant_int8, "from", per_token_quant_int8.__module__, flush=True)
    try:
        print("fused schema", torch.ops.sgl_kernel.rms_norm_dynamic_per_token_quant_custom.default._schema, flush=True)
    except Exception as e:
        print("fused schema unavailable:", e, flush=True)
    try:
        print("rmsnorm op exists:", hasattr(torch.ops.sgl_kernel, "rmsnorm"), flush=True)
    except Exception:
        pass

    torch.manual_seed(0)
    eps = 1e-20
    M, N = 64, 5120
    x = (torch.randn((M, N), device="cuda", dtype=torch.bfloat16) * 1.7)
    w = (1.0 + 0.02 * torch.randn((N,), device="cuda", dtype=torch.bfloat16))

    y = sgl_kernel.rmsnorm(x, w, eps)
    print("rmsnorm out", y.dtype, tuple(y.shape), flush=True)
    q_sep, s_sep = per_token_quant_int8(y)
    print("p2q out", q_sep.dtype, tuple(q_sep.shape), s_sep.dtype, tuple(s_sep.shape), flush=True)

    q_f, y_f, s_f = sgl_kernel.rms_norm_dynamic_per_token_quant_custom(
        x.contiguous(), w, eps, torch.int8)
    print("fused out", q_f.dtype, tuple(q_f.shape), y_f.dtype, tuple(y_f.shape),
          s_f.dtype, tuple(s_f.shape), flush=True)

    print("y_f vs rmsnorm y:", ulp_stats(y_f, y), flush=True)
    if y_f.shape != y.shape:
        print("shape mismatch y", y_f.shape, y.shape, flush=True)

    dq = (q_f.to(torch.int16) - q_sep.to(torch.int16)).abs()
    print("q fused vs sep: mismatch", int((dq != 0).sum().item()), "of", dq.numel(),
          "max_level", int(dq.max().item()), flush=True)
    ds = (s_f.float() - s_sep.float()).abs()
    denom = s_sep.float().abs().clamp_min(1e-30)
    print("scale fused vs sep: mismatch", int((ds != 0).sum().item()), "of", ds.numel(),
          "max_rel", float((ds / denom).max().item()), flush=True)

    # CPU-style fp64 reference of rmsnorm then int8 quant, to identify arithmetic.
    x64 = x.double()
    y64 = x64 * torch.rsqrt((x64 * x64).mean(dim=-1, keepdim=True) + eps) * w.double()
    y32 = y64.float()
    absmax64 = y64.abs().amax(dim=-1, keepdim=True)
    s_ref = (absmax64.clamp_min(1e-10) / 127.0).float()

    def cmp_q(name, qa, s_ref_):
        v = y64 / s_ref_.double()  # fp64 quotient, "exact" semantics
        q_rna = round_half_away(v)
        q_rne = torch.round(v)
        amb = (v - v.round()).abs() < 1e-6
        for rname, qr in (("rna", q_rna), ("rne", q_rne)):
            qr8 = qr.clamp(-128, 127).to(torch.int8)
            d = (qa.to(torch.int16) - qr8.to(torch.int16)).abs()
            print(f"{name} vs fp64 {rname}: mismatch {int((d!=0).sum())} of {d.numel()} "
                  f"max {int(d.max())} (ambiguous-elem {int(amb.sum())})", flush=True)

    cmp_q("fused", q_f, s_ref)
    cmp_q("sep", q_sep, s_ref)

    # Identify whether quantization source is bf16-rounded y or fp32 y.
    for name, ysrc in (("bf16(rmsnorm)", y), ("bf16(fp64 ref)", y32.bfloat16())):
        qq = quant_from_bf16(ysrc, s_ref)
        d = (q_f.to(torch.int16) - qq.to(torch.int16)).abs()
        print(f"fused vs quant({name}) w/ s_ref: mismatch {int((d!=0).sum())} "
              f"of {d.numel()} max {int(d.max())}", flush=True)
    # scales from the two candidate sources
    s_from_y = (y.float().abs().amax(-1, keepdim=True).clamp_min(1e-10) / 127.0)
    s_from_yf = (y_f.float().abs().amax(-1, keepdim=True).clamp_min(1e-10) / 127.0)
    s_from_ref = (y32.abs().amax(-1, keepdim=True).clamp_min(1e-10) / 127.0)
    for name, sc in (("max|y|/127", s_from_y), ("max|y_f|/127", s_from_yf),
                     ("max|y32_ref|/127", s_from_ref)):
        for qn, s in (("s_f", s_f), ("s_sep", s_sep)):
            rel = ((s.float() - sc).abs() / sc.abs().clamp_min(1e-30)).max().item()
            eq = int((s.float() == sc).sum().item())
            print(f"{qn} vs {name}: exact {eq}/{sc.numel()} max_rel {rel:.3e}", flush=True)

    # Crafted rows: absmax A, elements at near-tie multiples of A/127.
    A = torch.tensor(3.0, dtype=torch.bfloat16)
    k = torch.arange(1, 32, device="cuda", dtype=torch.float64)
    sA = float(A) / 127.0
    tie_vals = (k + 0.5) * sA
    rows = []
    for jitter in (0.0, 1e-6, -1e-6):
        row = torch.zeros(N, device="cuda", dtype=torch.bfloat16)
        row[0] = A
        tv = (tie_vals * (1.0 + jitter)).to(torch.bfloat16)
        row[1:1 + tv.numel()] = tv
        rows.append(row)
    xt = torch.stack(rows).contiguous()
    wt = torch.ones(N, device="cuda", dtype=torch.bfloat16)
    qt_f, yt_f, st_f = sgl_kernel.rms_norm_dynamic_per_token_quant_custom(
        xt, wt, eps, torch.int8)
    yt = sgl_kernel.rmsnorm(xt, wt, eps)
    qt_s, st_s = per_token_quant_int8(yt)
    print("tie rows: q_f", qt_f[:3, 1:12].tolist(), flush=True)
    print("tie rows: q_s", qt_s[:3, 1:12].tolist(), flush=True)
    print("tie rows: s_f", st_f.view(-1)[:3].tolist(), "s_s", st_s.view(-1)[:3].tolist(), flush=True)
    print("tie rows: y_f", yt_f[:3, 1:6].tolist(), flush=True)
    print("tie rows: y  ", yt[:3, 1:6].tolist(), flush=True)

    # Zero rows and huge/small magnitudes.
    xz = torch.zeros((2, N), device="cuda", dtype=torch.bfloat16)
    xz[1, 0] = 1e-4
    qz_f, yz_f, sz_f = sgl_kernel.rms_norm_dynamic_per_token_quant_custom(
        xz, w, eps, torch.int8)
    yz = sgl_kernel.rmsnorm(xz, w, eps)
    qz_s, sz_s = per_token_quant_int8(yz)
    print("zero rows: s_f", sz_f.view(-1).tolist(), "s_sep", sz_s.view(-1).tolist(),
          "q_f nonzero", int((qz_f != 0).sum()), "q_sep nonzero", int((qz_s != 0).sum()), flush=True)

    # Kernel identity via torch profiler (short replay).
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(3):
            _ = sgl_kernel.rmsnorm(x, w, eps)
            _ = per_token_quant_int8(y)
            _ = sgl_kernel.rms_norm_dynamic_per_token_quant_custom(x, w, eps, torch.int8)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runs",
                       "run_dev_gate0")
    os.makedirs(out, exist_ok=True)
    tr = os.path.abspath(os.path.join(out, "probe_trace.json"))
    prof.export_chrome_trace(tr)
    print("trace", tr, flush=True)
    for e in prof.key_averages():
        if e.key and (("rms" in e.key.lower()) or ("quant" in e.key.lower())
                      or ("norm" in e.key.lower())):
            print(f"KEY {e.key[:90]:92s} cpu_n={e.count} cuda_us={e.device_time_total:.2f}", flush=True)

    print("PROBE OK", flush=True)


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
