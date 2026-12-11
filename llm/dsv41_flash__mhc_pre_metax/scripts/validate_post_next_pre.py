#!/usr/bin/env python3
"""Bitwise validation of the fused post + next combine/RMSNorm/quant prototype.

Reference: deployed mcoplib TileLang mhc_post + deployed mhc_pre (delayed,
quant none) on the post output + deployed separate per-token INT8/pack quant.
Prototype: post+collapse kernel -> vendor projection -> epilogue reading the
pre-collapsed row (coefficients + sumsq + norm + quant).
"""

from __future__ import annotations

import argparse
import importlib.util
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
        return {"name": name, "shape_a": list(a.shape),
                "shape_b": list(b.shape), "dtype_a": str(a.dtype),
                "dtype_b": str(b.dtype)}
    if a.dtype.is_floating_point:
        d = (a.float() - b.float()).abs()
        return {"name": name, "bit_equal": bool(torch.equal(a, b)),
                "max_abs": float(d.max().item()),
                "n_diff": int((d != 0).sum().item()), "n": int(a.numel())}
    d = (a.to(torch.int16) - b.to(torch.int16)).abs()
    return {"name": name, "bit_equal": bool(torch.equal(a, b)),
            "max_abs": int(d.max().item()),
            "n_diff": int((d != 0).sum().item()), "n": int(a.numel())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", default="1,2,3,4,5,6,7,8,10,12,14,15,16,20,"
                                       "24,28,32,40,48,56,60,64,96,128,176,"
                                       "256,384,512,768,1024,2539,2048,"
                                       "4096,8192,16384")
    ap.add_argument("--candidate", default="src/mhc_pre_ext.py")
    ap.add_argument("--out", default="runs/post_next_pre/post_next_pre.json")
    args = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, root)
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    from mcoplib.tilelang_mhc_post import mhc_post as deployed_post
    from mcoplib.mhc import mhc_pre as deployed_pre
    from sglang.kernels.ops.quantization.int8_kernel import (
        per_token_quant_int8, per_token_quant_int8_pack,
    )
    spec = importlib.util.spec_from_file_location(
        "mhc_ext_mod", os.path.join(root, args.candidate))
    ext = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ext)
    if not ext.available():
        raise SystemExit("epilogue library missing; run scripts/build_ext.sh")

    H, HC, K = 5120, 4, 20480
    results = {}
    for M in [int(s) for s in args.shapes.split(",") if s.strip()]:
        g = torch.Generator(device=device).manual_seed(7000 + M)
        residual = torch.randn(M, HC, H, generator=g, device=device).to(
            torch.bfloat16).contiguous()
        x = torch.randn(M, H, generator=g, device=device).to(
            torch.bfloat16).contiguous()
        post_mix = (torch.rand(M, HC, generator=g, device=device) * 1.5
                    ).float().contiguous()
        comb = (torch.rand(M, HC, HC, generator=g, device=device)
                ).float().contiguous()
        fn = (torch.randn(24, K, generator=g, device=device) * 0.02).to(
            torch.float32).contiguous()
        sc = torch.ones(3, device=device)
        base = torch.zeros(24, device=device)
        nw = ((torch.randn(H, generator=g, device=device) * 0.02 + 1.0)
              .to(torch.bfloat16).contiguous())
        pre_next = (torch.rand(M, HC, generator=g, device=device) * 0.8 + 0.1
                    ).float().contiguous()

        post_ref = deployed_post(x, residual, post_mix, comb)
        pre_out_ref = torch.empty_like(pre_next)
        post_n, comb_n, rows_ref = deployed_pre(
            post_ref, fn, sc, base, 1e-6, 1e-6, 1e-6, 2.0, 20,
            norm_weight=nw, norm_eps=1e-6, pre_mix_in=pre_next,
            pre_mix_out=pre_out_ref, quant_mode="none",
        )
        post_n = post_n.reshape(M, HC)
        comb_n = comb_n.reshape(M, HC * HC)
        xq_r, s_r = per_token_quant_int8(rows_ref)
        s_r = s_r.reshape(M)
        packed_r = per_token_quant_int8_pack(rows_ref)
        packed_r_bytes = packed_r.view(torch.int8)
        packed_r_payload = packed_r_bytes[:, :5124]
        pack_scale_r = packed_r.view(torch.float32)[:, 1280].reshape(M)

        rec = {"M": M}
        for mode in ("none", "int8", "pack_int8"):
            rn, pre_out, *outs = ext.mhc_post_next_pre_candidate(
                x, residual, post_mix, comb, fn, sc, base, 1e-6, 1e-6,
                1e-6, 2.0, 20, norm_weight=nw, norm_eps=1e-6,
                pre_mix_next_in=pre_next, quant_mode=mode,
            )
            torch.cuda.synchronize()
            if mode == "none":
                post_o, comb_o, rows_o = outs
                rec[mode] = {
                    "residual_new": eq_stats(rn, post_ref, "residual_new"),
                    "pre_mix_out": eq_stats(pre_out, pre_out_ref, "pre_mix_out"),
                    "post": eq_stats(post_o.reshape(M, HC), post_n, "post"),
                    "comb": eq_stats(comb_o.reshape(M, HC * HC), comb_n, "comb"),
                    "rows": eq_stats(rows_o, rows_ref, "rows"),
                }
            elif mode == "int8":
                post_o, comb_o, xq_o, s_o, rows_o = outs
                rec[mode] = {
                    "residual_new": eq_stats(rn, post_ref, "residual_new"),
                    "pre_mix_out": eq_stats(pre_out, pre_out_ref, "pre_mix_out"),
                    "int8": eq_stats(xq_o, xq_r, "int8"),
                    "int8_scale": eq_stats(s_o.reshape(M), s_r, "int8_scale"),
                    "rows": eq_stats(rows_o, rows_ref, "rows"),
                }
            else:
                post_o, comb_o, packed_o, s_o, rows_o, xq_o = outs
                packed_o_payload = packed_o.view(torch.int8)[:, :5124]
                pack_scale_o = packed_o.view(torch.float32)[:, 1280].reshape(M)
                rec[mode] = {
                    "residual_new": eq_stats(rn, post_ref, "residual_new"),
                    "pre_mix_out": eq_stats(pre_out, pre_out_ref, "pre_mix_out"),
                    "pack_payload": eq_stats(packed_o_payload,
                                             packed_r_payload, "pack_payload"),
                    "pack_scale": eq_stats(pack_scale_o, pack_scale_r,
                                           "pack_scale"),
                    "rows": eq_stats(rows_o, rows_ref, "rows"),
                    "int8_unpacked": {
                        "skip": True,
                        "reason": "installed 4-return pack op does not expose "
                                  "the unpacked int8; the source-tree "
                                  "6-return output_quant_int8 would",
                    },
                }
        results[str(M)] = rec
        ok = all(
            v.get("bit_equal", False)
            for mode in rec.values() if isinstance(mode, dict)
            for k, v in mode.items() if isinstance(v, dict) and v.get("n_diff") is not None
        )
        print(json.dumps({str(M): {"all_bitwise": ok,
                                   "none": rec["none"]}}), flush=True)
        del (residual, x, post_mix, comb, fn, nw, pre_next, post_ref,
             pre_out_ref, post_n, comb_n, rows_ref, xq_r, s_r, packed_r)
        torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(results, open(args.out, "w"), indent=2, default=str)
    print("WROTE", args.out)


if __name__ == "__main__":
    raise SystemExit(main())
