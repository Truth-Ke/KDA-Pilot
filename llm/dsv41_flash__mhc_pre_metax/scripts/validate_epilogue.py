#!/usr/bin/env python3
"""Bitwise validation: task-workspace epilogue vs the deployed two-step path.

Compares, on model shapes:
  post / comb / pre_mix_out / BF16 norm rows  vs mcoplib.mhc.mhc_pre(none)
  INT8 + scale                               vs per_token_quant_int8(rows)
  packed INT8 container                      vs per_token_quant_int8_pack(rows)
Every comparison is exact (torch.equal); mismatch counts and max diffs are
recorded, never hidden.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch


def eq_stats(a, b, name):
    if a is None or b is None:
        return {"name": name, "skip": True}
    a = a.contiguous()
    b = b.contiguous()
    if a.shape != b.shape or a.dtype != b.dtype:
        return {"name": name, "shape_a": list(a.shape), "shape_b": list(b.shape),
                "dtype_a": str(a.dtype), "dtype_b": str(b.dtype)}
    if a.dtype.is_floating_point:
        d = (a.float() - b.float()).abs()
        return {
            "name": name, "bit_equal": bool(torch.equal(a, b)),
            "max_abs": float(d.max().item()),
            "n_diff": int((d != 0).sum().item()), "n": int(d.numel()),
        }
    d = (a.to(torch.int16) - b.to(torch.int16)).abs()
    return {
        "name": name, "bit_equal": bool(torch.equal(a, b)),
        "max_abs": int(d.max().item()),
        "n_diff": int((d != 0).sum().item()), "n": int(d.numel()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", default="4,15,60")
    ap.add_argument("--out", default="runs/run_dev_ext/bitwise.json")
    ap.add_argument("--candidate", default="src/mhc_pre_ext.py")
    args = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, root)
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    from eval import deployed as D
    from sglang.kernels.ops.quantization.int8_kernel import (
        per_token_quant_int8, per_token_quant_int8_pack,
    )
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "mhc_ext_mod", os.path.join(root, args.candidate))
    ext = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ext)
    if not ext.available():
        raise SystemExit("epilogue library missing; run scripts/build_ext.sh")

    H, HC, K = 5120, 4, 20480
    results = {}
    for M in [int(s) for s in args.shapes.split(",")]:
        g = torch.Generator(device=device).manual_seed(4000 + M)
        residual = torch.randn(M, HC, H, generator=g, device=device).to(
            torch.bfloat16).contiguous()
        fn = (torch.randn(24, K, generator=g, device=device) * 0.02).to(
            torch.float32).contiguous()
        sc = torch.ones(3, device=device)
        base = torch.zeros(24, device=device)
        nw = ((torch.randn(H, generator=g, device=device) * 0.02 + 1.0)
              .to(torch.bfloat16).contiguous())
        pre_in = (torch.rand(M, HC, generator=g, device=device) * 0.8 + 0.1
                  ).float().contiguous()
        pre_out_ref = torch.empty_like(pre_in)

        # deployed reference: mcoplib big-fuse (quant none), delayed contract
        post_r, comb_r, rows_r = D.mhc_pre_delayed(
            residual, fn, sc, base, 1e-6, 1e-6, 1e-6, 2.0, 20,
            norm_weight=nw, norm_eps=1e-6, pre_mix_in=pre_in,
            pre_mix_out=pre_out_ref,
        )
        post_r = post_r.reshape(M, HC)
        comb_r = comb_r.reshape(M, HC * HC)
        # deployed separate INT8 / packed quant on the BF16 norm rows
        xq_r, s_r = per_token_quant_int8(rows_r)
        packed_r = per_token_quant_int8_pack(rows_r)

        # our candidate: delayed contract, quant none
        post_o, comb_o, rows_o = ext.mhc_pre_candidate_ext(
            residual, fn, sc, base, 1e-6, 1e-6, 1e-6, 2.0, 20,
            norm_weight=nw, norm_eps=1e-6, pre_mix_in=pre_in,
            pre_mix_out=None, quant_mode="none",
        )
        post_o = post_o.reshape(M, HC)
        comb_o = comb_o.reshape(M, HC * HC)
        pre_out_o = torch.empty_like(pre_in)
        # rerun with an out tensor to compare pre_mix_out
        post_o2, comb_o2, rows_o2 = ext.mhc_pre_candidate_ext(
            residual, fn, sc, base, 1e-6, 1e-6, 1e-6, 2.0, 20,
            norm_weight=nw, norm_eps=1e-6, pre_mix_in=pre_in,
            pre_mix_out=pre_out_o, quant_mode="none",
        )
        post_i, comb_i, xq_o, s_o, rows_i = ext.mhc_pre_candidate_ext(
            residual, fn, sc, base, 1e-6, 1e-6, 1e-6, 2.0, 20,
            norm_weight=nw, norm_eps=1e-6, pre_mix_in=pre_in,
            pre_mix_out=None, quant_mode="int8",
        )
        post_p, comb_p, packed_o, s_p, rows_p, xq_p = ext.mhc_pre_candidate_ext(
            residual, fn, sc, base, 1e-6, 1e-6, 1e-6, 2.0, 20,
            norm_weight=nw, norm_eps=1e-6, pre_mix_in=pre_in,
            pre_mix_out=None, quant_mode="pack_int8",
        )
        torch.cuda.synchronize()

        packed_r_bytes = packed_r.view(torch.int8)
        packed_o_bytes = packed_o.view(torch.int8)
        # The deployed pack op writes data + embedded scale but leaves the
        # 508 padding bytes uninitialised; compare the written region only.
        pad_r = packed_r_bytes[:, 5124:]
        pad_o = packed_o_bytes[:, 5124:]
        pad_nonzero = int((pad_r != 0).sum().item())
        packed_ref_scale = (
            packed_r_bytes[:, 5120:5124].contiguous().view(torch.float32)
            .reshape(-1)
        )
        packed_our_scale = (
            packed_o_bytes[:, 5120:5124].contiguous().view(torch.float32)
            .reshape(-1)
        )
        rec = {
            "M": M,
            "post": eq_stats(post_r, post_o, "post"),
            "comb": eq_stats(comb_r, comb_o, "comb"),
            "rows": eq_stats(rows_r, rows_o, "rows"),
            "pre_mix_out": eq_stats(pre_out_ref, pre_out_o, "pre_mix_out"),
            "int8": eq_stats(xq_r, xq_o, "int8"),
            "int8_scale": eq_stats(s_r.reshape(-1), s_o.reshape(-1), "int8_scale"),
            "packed_data": eq_stats(
                packed_r_bytes[:, :5120], packed_o_bytes[:, :5120],
                "packed_data"),
            "packed_scale_embedded": eq_stats(
                packed_ref_scale, packed_our_scale, "packed_scale_embedded"),
            "packed_scale_field_vs_embedded": eq_stats(
                packed_ref_scale, s_p.reshape(-1),
                "packed_scale_field_vs_embedded"),
            "packed_padding_ref_nonzero_bytes": pad_nonzero,
            "packed_padding_differs": eq_stats(pad_r, pad_o, "padding"),
        }
        results[str(M)] = rec
        print(json.dumps({str(M): rec}, indent=1), flush=True)
        del residual, fn, nw, pre_in, pre_out_ref
        torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(results, open(args.out, "w"), indent=2, default=str)
    print("WROTE", args.out)


if __name__ == "__main__":
    raise SystemExit(main())
