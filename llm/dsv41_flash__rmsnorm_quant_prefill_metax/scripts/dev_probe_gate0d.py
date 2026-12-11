"""Gate 0d: confirm fused rounding mode (rne vs rna) and scale exactness."""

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


def main():
    torch.cuda.set_device(0)
    import sgl_kernel
    from sglang.kernels.ops.quantization.int8_kernel import per_token_quant_int8

    eps = 1e-20
    N = 5120
    w = (1.0 + 0.02 * torch.randn((N,), device="cuda", dtype=torch.bfloat16))
    gen = torch.Generator(device="cuda").manual_seed(11)

    for M in (15, 60, 176, 2539):
        x = (torch.randn((M, N), device="cuda", dtype=torch.bfloat16,
                         generator=gen) * 1.7)
        y = sgl_kernel.rmsnorm(x, w, eps)
        q_s, s_s = per_token_quant_int8(y)
        q_f, y_f, s_f = sgl_kernel.rms_norm_dynamic_per_token_quant_custom(
            x, w, eps, torch.int8)
        yf = y_f.float()
        sf = s_f.float()
        absmax = yf.abs().amax(-1, keepdim=True)

        s_exact = (absmax.clamp_min(1e-10) / 127.0)
        print(f"M={M}: s_f == max|y|/127 rows: "
              f"{int((s_f == s_exact).sum())}/{M}; "
              f"s_sep == max|y|/127 rows: "
              f"{int((s_s == (y.float().abs().amax(-1, keepdim=True).clamp_min(1e-10) / 127.0)).sum())}/{M}")

        rcp = torch.div(torch.ones_like(sf), sf)
        q_rcp_rna = rna(yf * rcp).clamp(-128, 127).to(torch.int8)
        q_rcp_rne = torch.round(yf * rcp).clamp(-128, 127).to(torch.int8)
        div = yf / sf
        q_div_rna = rna(div).clamp(-128, 127).to(torch.int8)
        q_div_rne = torch.round(div).clamp(-128, 127).to(torch.int8)
        mul127 = torch.div(torch.full_like(absmax, 127.0), absmax.clamp_min(1e-10))
        q_m127_rna = rna(yf * mul127).clamp(-128, 127).to(torch.int8)
        q_m127_rne = torch.round(yf * mul127).clamp(-128, 127).to(torch.int8)
        for nm, qi in (("rcp_rna", q_rcp_rna), ("rcp_rne", q_rcp_rne),
                       ("div_rna", q_div_rna), ("div_rne", q_div_rne),
                       ("m127_rna", q_m127_rna), ("m127_rne", q_m127_rne)):
            a, b = mism(q_f, qi)
            print(f"    fused vs {nm}: {a:6d} max {b}")
        a, b = mism(q_f, q_s)
        print(f"    fused vs deployed sep: {a} max {b}")

        # Dump mismatches of the best ideal, if any.
        d = (q_f.to(torch.int16) - q_rcp_rne.to(torch.int16)).abs()
        idx = (d != 0).nonzero()[:6]
        for ii in idx:
            r, c = int(ii[0]), int(ii[1])
            print(f"    m=rne mismatch row {r} col {c}: y={yf[r, c].item():.9g} "
                  f"s={sf[r, 0].item():.9g} qy={float(yf[r, c] * rcp[r, 0]):.9g} "
                  f"qd={float(div[r, c]):.9g} q_f={int(q_f[r, c])} q_s={int(q_s[r, c])}")

    print("PROBE4 OK")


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
