"""Gate 0b: identify fused vs separate quant arithmetic against fp32 ideals.

Ideals computed from the hardware bf16 norm output y (bit-exact to rmsnorm) and
per-row absmax:
  div_rna : round_half_away(y / scale), scale = absmax/127  (fp32 division)
  div_rne : round_half_even(y / scale)
  mul_rcp : round_half_away(y * (1/scale))                 (reciprocal multiply)
  mul_127 : round_half_away(y * (127/absmax))              (deployed kernel form)
All in fp32, matching dtype of the hardware tensors.
"""

from __future__ import annotations

import os
import sys
import traceback

import torch


def rna(v):
    return torch.sign(v) * torch.floor(torch.abs(v) + 0.5)


def stats(name, qa, qb):
    d = (qa.to(torch.int16) - qb.to(torch.int16)).abs()
    n = int((d != 0).sum())
    print(f"{name}: mismatch {n} / {d.numel()}  max {int(d.max()) if d.numel() else 0}")
    if n:
        idx = (d != 0).nonzero()[:8]
        for i in idx:
            r, c = int(i[0]), int(i[1])
            print(f"   row {r} col {c}: qa={int(qa[r, c])} qb={int(qb[r, c])}")
    return n


def main():
    torch.cuda.set_device(0)
    import sgl_kernel
    from sglang.kernels.ops.quantization.int8_kernel import per_token_quant_int8

    eps = 1e-20
    torch.manual_seed(1)
    M, N = 256, 5120
    x = (torch.randn((M, N), device="cuda", dtype=torch.bfloat16) * 1.7)
    w = (1.0 + 0.02 * torch.randn((N,), device="cuda", dtype=torch.bfloat16))

    y = sgl_kernel.rmsnorm(x, w, eps)
    q_s, s_s = per_token_quant_int8(y)
    q_f, y_f, s_f = sgl_kernel.rms_norm_dynamic_per_token_quant_custom(
        x, w, eps, torch.int8)
    print("y_f == rmsnorm y:", bool(torch.equal(y_f, y)))

    yf = y.float()
    sf = s_f.float()                      # (M,1)
    absmax = sf * 127.0                   # fp32 value faithful to scale
    absmax_direct = yf.abs().amax(-1, keepdim=True)
    print("s_f == max|y|/127 exact:",
          bool(torch.equal(s_f, (absmax_direct.clamp_min(1e-10) / 127.0))))

    div = yf / sf
    q_div_rna = rna(div).clamp(-128, 127).to(torch.int8)
    q_div_rne = torch.round(div).clamp(-128, 127).to(torch.int8)
    rcp = torch.div(torch.ones_like(sf), sf)
    q_rcp_rna = rna(yf * rcp).clamp(-128, 127).to(torch.int8)
    mul127 = torch.div(torch.full_like(absmax, 127.0), absmax_direct.clamp_min(1e-10))
    q_127_rna = rna(yf * mul127).clamp(-128, 127).to(torch.int8)

    print("--- fused q vs fp32 ideals ---")
    for nm, qi in (("div_rna", q_div_rna), ("div_rne", q_div_rne),
                   ("rcp_rna", q_rcp_rna), ("mul127_rna", q_127_rna)):
        stats("fused vs " + nm, q_f, qi)
    print("--- separate q vs fp32 ideals ---")
    for nm, qi in (("div_rna", q_div_rna), ("div_rne", q_div_rne),
                   ("rcp_rna", q_rcp_rna), ("mul127_rna", q_127_rna)):
        stats("sep vs " + nm, q_s, qi)

    # Exact-tie census: elements where fp32 y*127/absmax is exactly k+0.5.
    q127 = yf * mul127
    frac = q127 - torch.floor(q127)
    tie = (frac == 0.5)
    print("exact ties in mul127 fp32:", int(tie.sum()))
    if int(tie.sum()):
        vals = q127[tie]
        print("   tie values:", vals[:10].tolist())
        qf_t = q_f[tie.long().bool()] if tie.dtype == torch.bool else None
        print("   fused q at ties:", torch.masked_select(q_f, tie)[:10].tolist())
        print("   sep q at ties:", torch.masked_select(q_s, tie)[:10].tolist())
        print("   rna at ties:", torch.masked_select(q_div_rna, tie)[:10].tolist())
        print("   rne at ties:", torch.masked_select(q_div_rne, tie)[:10].tolist())

    # Different M regimes (block/vec selection may change).
    for MM in (1, 2, 4, 15, 60, 176):
        xx = (torch.randn((MM, N), device="cuda", dtype=torch.bfloat16) * 1.7)
        yy = sgl_kernel.rmsnorm(xx, w, eps)
        qq_s, ss_s = per_token_quant_int8(yy)
        qq_f, yy_f, ss_f = sgl_kernel.rms_norm_dynamic_per_token_quant_custom(
            xx, w, eps, torch.int8)
        same_y = bool(torch.equal(yy_f, yy))
        dd = (qq_f.to(torch.int16) - qq_s.to(torch.int16)).abs()
        print(f"M={MM:4d}: y exact={same_y} q_mismatch={int((dd!=0).sum())}/{dd.numel()} "
              f"max={int(dd.max())} scale_mismatch={int((ss_f!=ss_s).sum())}/{MM}")

    # Tiny / zero rows: map the scale clamp.
    for amp in (0.0, 1e-12, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4):
        xt = torch.zeros((1, N), device="cuda", dtype=torch.bfloat16)
        xt[0, 0] = amp
        qq_f, yy_f, ss_f = sgl_kernel.rms_norm_dynamic_per_token_quant_custom(
            xt, w, eps, torch.int8)
        yy = sgl_kernel.rmsnorm(xt, w, eps)
        qq_s, ss_s = per_token_quant_int8(yy)
        print(f"amp={amp:g}: absmax(y)={float(yy.float().abs().max()):.6g} "
              f"s_f={float(ss_f):.6g} s_sep={float(ss_s):.6g} "
              f"qmax_f={int(qq_f.abs().max())} qmax_sep={int(qq_s.abs().max())}")

    print("PROBE2 OK")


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
