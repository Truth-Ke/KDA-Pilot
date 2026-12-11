"""Gate 0c: full ideal table + y divergence census per M.

Writes a compact report to stdout; run with -u. No performance claims.
"""

from __future__ import annotations

import os
import sys
import traceback

import torch


def rna(v):
    return torch.sign(v) * torch.floor(torch.abs(v) + 0.5)


def mism(qa, qb):
    d = (qa.to(torch.int16) - qb.to(torch.int16)).abs()
    return int((d != 0).sum()), int(d.max()) if d.numel() else 0


def ulp(a, b):
    ai = a.view(torch.int16).to(torch.int32)
    bi = b.view(torch.int16).to(torch.int32)
    d = (ai - bi).abs()
    return int((d != 0).sum()), int(d.max()) if d.numel() else 0


def ideals(y_f, s_f, absmax_direct):
    yf = y_f.float()
    sf = s_f.float()
    div = yf / sf
    q_div_rna = rna(div).clamp(-128, 127).to(torch.int8)
    q_div_rne = torch.round(div).clamp(-128, 127).to(torch.int8)
    rcp = torch.div(torch.ones_like(sf), sf)
    q_rcp_rna = rna(yf * rcp).clamp(-128, 127).to(torch.int8)
    mul127 = torch.div(torch.full_like(absmax_direct, 127.0),
                       absmax_direct.clamp_min(1e-10))
    q_127_rna = rna(yf * mul127).clamp(-128, 127).to(torch.int8)
    return dict(div_rna=q_div_rna, div_rne=q_div_rne, rcp_rna=q_rcp_rna,
                mul127_rna=q_127_rna), mul127


def main():
    torch.cuda.set_device(0)
    import sgl_kernel
    from sglang.kernels.ops.quantization.int8_kernel import per_token_quant_int8

    eps = 1e-20
    N = 5120
    w = (1.0 + 0.02 * torch.randn((N,), device="cuda", dtype=torch.bfloat16))
    gen = torch.Generator(device="cuda").manual_seed(7)

    for M in (1, 4, 15, 60, 176, 2539):
        x = (torch.randn((M, N), device="cuda", dtype=torch.bfloat16,
                         generator=gen) * 1.7)
        y = sgl_kernel.rmsnorm(x, w, eps)
        q_s, s_s = per_token_quant_int8(y)
        q_f, y_f, s_f = sgl_kernel.rms_norm_dynamic_per_token_quant_custom(
            x, w, eps, torch.int8)
        yn, ymax = ulp(y_f, y)
        qn, qmax = mism(q_f, q_s)
        absmax_direct = y_f.float().abs().amax(-1, keepdim=True)
        idl, mul127 = ideals(y_f, s_f, absmax_direct)
        print(f"M={M}: y_ulp_mismatch={yn}/{y_f.numel()} max={ymax}  "
              f"q_mismatch={qn}/{q_f.numel()} max={qmax}  "
              f"s_mismatch={int((s_f != s_s).sum())}/{M}")
        for nm, qi in idl.items():
            a, b = mism(q_f, qi)
            c, d = mism(q_s, qi)
            print(f"    fused vs {nm:10s}: {a:6d} max {b}   |  sep vs {nm:10s}: {c:6d} max {d}")
        # rows where y is bit-equal: pure arithmetic difference
        if yn:
            roweq = (y_f.view(torch.int16) == y.view(torch.int16)).all(dim=1)
            n_eq = int(roweq.sum())
            sub_f = q_f[roweq]
            sub_s = q_s[roweq]
            a, b = mism(sub_f, sub_s)
            if False:
                pass
            print(f"    y-equal rows {n_eq}/{M}: q mismatch on those rows "
                  f"{a}/{sub_f.numel()} max {b}")
        # distance-to-boundary of mismatched elements under deployed quotient
        q127 = y_f.float() * mul127
        frac = (q127 - torch.floor(q127) - 0.5).abs()
        d = (q_f.to(torch.int16) - q_s.to(torch.int16)).abs() != 0
        if int(d.sum()):
            print(f"    |frac-0.5| at mismatches: min {float(frac[d].min()):.2e} "
                  f"p50 {float(frac[d].median()):.2e} max {float(frac[d].max()):.2e}")

    # y exactness vs fp64 reference at the M where divergence appears.
    for M in (60, 176):
        x = (torch.randn((M, N), device="cuda", dtype=torch.bfloat16,
                         generator=gen) * 1.7)
        y = sgl_kernel.rmsnorm(x, w, eps)
        q_f, y_f, s_f = sgl_kernel.rms_norm_dynamic_per_token_quant_custom(
            x, w, eps, torch.int8)
        x64 = x.double()
        y64 = x64 * torch.rsqrt((x64 * x64).mean(-1, keepdim=True) + eps) * w.double()
        y_ref_bf = y64.float().bfloat16()
        e1 = ulp(y_f, y_ref_bf)
        e2 = ulp(y, y_ref_bf)
        print(f"M={M}: fused_y vs bf16(fp64 ref): {e1}   deployed_y vs bf16(fp64 ref): {e2}")

    print("PROBE3 OK")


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
