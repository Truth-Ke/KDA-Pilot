#!/usr/bin/env python3
"""Model-QA equivalence evidence for a plain-mode replacement.

The deployed V4.1 model calls mhc_pre in the *delayed* contract: sublayer k's
collapse uses the pre coefficients computed from sublayer k-1's residual
(`pre_mix_in=previous_pre`).  A plain-mode callable computes the pre
coefficients from the current residual and collapses with them.  This script
quantifies that semantic difference with the deployed mcoplib kernels as the
oracle on representative model shapes:

  pre_prev   = pre(x_prev)        (sentinel call: pre_mix_out only)
  pre_cur    = pre(x_cur)
  y_plain    = plain(x_cur)                       (candidate contract)
  y_dly_own  = delayed(x_cur, pre_mix_in=pre_cur) (isolates the rounding mode)
  y_dly_prev = delayed(x_cur, pre_mix_in=pre_prev)(the deployed model's call)

Limitation: x_prev/x_cur are independent draws from the harness distribution,
not the model's real residual stream; the numbers show the scale of the
semantic gap, not a served logit comparison.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", default="4,60,256")
    ap.add_argument("--out", default="runs/run_dev_qa/qa_equivalence.json")
    args = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, root)
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    from eval import deployed as D

    if not D.available():
        raise SystemExit("mcoplib unavailable: " + str(D.describe()))

    H, HC, K = 5120, 4, 20480
    res = {}
    for M in [int(s) for s in args.shapes.split(",")]:
        g = torch.Generator(device=device).manual_seed(7000 + M)
        x_prev = torch.randn(M, HC, H, generator=g, device=device).to(
            torch.bfloat16
        ).contiguous()
        x_cur = torch.randn(M, HC, H, generator=g, device=device).to(
            torch.bfloat16
        ).contiguous()
        fn = (torch.randn(24, K, generator=g, device=device) * 0.02).to(
            torch.float32
        ).contiguous()
        sc = torch.ones(3, device=device)
        base = torch.zeros(24, device=device)
        nw = (
            (torch.randn(H, generator=g, device=device) * 0.02 + 1.0)
            .to(torch.bfloat16).contiguous()
        )

        def pre_of(x):
            out = torch.empty(M, HC, device=device, dtype=torch.float32)
            # sentinel mode: pre_mix_out without pre_mix_in saves pre(x)
            _mhc = D._mhc
            _mhc.mhc_pre(
                x, fn, sc, base, 1e-6, 1e-6, 1e-6, 2.0, 20,
                norm_weight=nw, norm_eps=1e-6, pre_mix_out=out,
                quant_mode="none",
            )
            return out.clone()

        pre_prev = pre_of(x_prev)
        pre_cur = pre_of(x_cur)

        post_p, comb_p, y_plain = D.mhc_pre_plain(
            x_cur, fn, sc, base, 1e-6, 1e-6, 1e-6, 2.0, 20,
            norm_weight=nw, norm_eps=1e-6,
        )
        po = torch.empty_like(pre_cur)
        _, _, y_dly_own = D.mhc_pre_delayed(
            x_cur, fn, sc, base, 1e-6, 1e-6, 1e-6, 2.0, 20,
            norm_weight=nw, norm_eps=1e-6, pre_mix_in=pre_cur, pre_mix_out=po,
        )
        po2 = torch.empty_like(pre_cur)
        _, _, y_dly_prev = D.mhc_pre_delayed(
            x_cur, fn, sc, base, 1e-6, 1e-6, 1e-6, 2.0, 20,
            norm_weight=nw, norm_eps=1e-6, pre_mix_in=pre_prev,
            pre_mix_out=po2,
        )
        torch.cuda.synchronize()

        def diff(a, b):
            a = a.float()
            b = b.float()
            d = (a - b).abs()
            return {
                "max_abs": float(d.max().item()),
                "mean_abs": float(d.mean().item()),
                "p99_abs": float(torch.quantile(d.flatten(), 0.99).item()),
            }

        rec = {
            "M": M,
            "pre_prev_vs_pre_cur": diff(pre_prev, pre_cur),
            "pre_value_stats": {
                "cur_mean": float(pre_cur.mean().item()),
                "cur_min": float(pre_cur.min().item()),
                "cur_max": float(pre_cur.max().item()),
            },
            "y_delayed_own_vs_plain": diff(y_dly_own, y_plain),
            "y_delayed_prev_vs_delayed_own": diff(y_dly_prev, y_dly_own),
            "y_delayed_prev_vs_plain": diff(y_dly_prev, y_plain),
            "y_plain_bf16_scale": float(y_plain.float().abs().mean().item()),
            "post_scale_mean_abs": float(post_p.float().abs().mean().item()),
            "comb_scale_mean_abs": float(comb_p.float().abs().mean().item()),
        }
        res[str(M)] = rec
        print(json.dumps({str(M): rec}, indent=1), flush=True)
        del x_prev, x_cur, fn, nw, pre_prev, pre_cur, po, po2
        torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=2)
    print("WROTE", args.out)


if __name__ == "__main__":
    raise SystemExit(main())
