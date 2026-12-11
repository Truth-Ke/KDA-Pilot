#!/usr/bin/env python3
"""Compare the installed official mcoplib quantized mhc_pre with the deployed
separate path and the task-workspace bitwise epilogue, on the 35-shape sweep.

Official contract (source tree mcoplib/mhc.py + include/mhc_pre_big_fuse.h):
  quant_mode='int8'      -> 5 returns: post, comb, layer_input_int8,
                                      quant_scales, output_rms
  quant_mode='pack_int8' -> 6 returns: post, comb, packed_bf16,
                                      quant_scales, output_rms,
                                      output_quant_int8
The installed build (0.4.15+g28d5782) exposes only `quant_scales` on the
native op, so its wrapper returns 4 values; this script records that skew and
compares what the installed API does expose.

Run on GPU1 only, service stopped. Writes a JSON with per-shape exact stats.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys

import torch


def diff_stats_i8(a, b, name):
    a = a.contiguous()
    b = b.contiguous()
    if a.shape != b.shape:
        return {"name": name, "shape_a": list(a.shape), "shape_b": list(b.shape)}
    d = (a.to(torch.int16) - b.to(torch.int16)).abs()
    n = int(a.numel())
    nd = int((d != 0).sum().item())
    return {"name": name, "n": n, "n_diff": nd,
            "pct_diff": 100.0 * nd / n if n else 0.0,
            "max_lsb": int(d.max().item()) if n else 0}


def diff_stats_f32(a, b, name):
    a = a.float().contiguous()
    b = b.float().contiguous()
    if a.shape != b.shape:
        return {"name": name, "shape_a": list(a.shape), "shape_b": list(b.shape)}
    d = (a - b).abs()
    denom = b.abs().clamp_min(1e-30)
    rel = (d / denom).max().item() if a.numel() else 0.0
    return {"name": name, "n": int(a.numel()),
            "n_diff": int((d != 0).sum().item()),
            "max_abs": float(d.max().item()) if a.numel() else 0.0,
            "max_rel": float(rel)}


def eq_stats(a, b, name):
    a = a.contiguous()
    b = b.contiguous()
    if a.shape != b.shape:
        return {"name": name, "shape_a": list(a.shape), "shape_b": list(b.shape)}
    if a.dtype.is_floating_point:
        return {"name": name, "bit_equal": bool(torch.equal(a, b)),
                **{k: v for k, v in diff_stats_f32(a, b, name).items()
                   if k not in ("name",)}}
    return {"name": name, "bit_equal": bool(torch.equal(a, b)),
            **{k: v for k, v in diff_stats_i8(a, b, name).items()
               if k not in ("name",)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", default="1,2,3,4,5,6,7,8,10,12,14,15,16,20,"
                                       "24,28,32,40,48,56,60,64,96,128,176,"
                                       "256,384,512,768,1024,2539,2048,"
                                       "4096,8192,16384")
    ap.add_argument("--candidate", default="src/mhc_pre_ext.py")
    ap.add_argument("--out", default="runs/official_compare/official_compare.json")
    args = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, root)
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    from eval import deployed as D
    from sglang.kernels.ops.quantization.int8_kernel import (
        per_token_quant_int8, per_token_quant_int8_pack,
    )
    from mcoplib.mhc import mhc_pre as official_mhc_pre
    from mcoplib import op as mcoplib_op
    import importlib.util as iu

    spec = iu.spec_from_file_location(
        "mhc_ext_mod", os.path.join(root, args.candidate))
    ext = iu.module_from_spec(spec)
    spec.loader.exec_module(ext)
    if not ext.available():
        raise SystemExit("epilogue library missing; run scripts/build_ext.sh")

    native_sig = str(getattr(mcoplib_op.mhc_pre_big_fuse_out, "__doc__", ""))[:2000]
    results = {
        "official_source_contract": {
            "int8_returns": ["post", "comb", "layer_input_int8",
                             "quant_scales", "output_rms"],
            "pack_int8_returns": ["post", "comb", "packed_bf16",
                                  "quant_scales", "output_rms",
                                  "output_quant_int8"],
            "source": "mcoplib-0.4.15/mcoplib/mhc.py:133-330; "
                      "include/mhc_pre_big_fuse.h",
        },
        "installed_native_signature": native_sig,
        "shapes": {},
    }
    H, HC, K = 5120, 4, 20480
    shapes = [int(s) for s in args.shapes.split(",") if s.strip()]
    for M in shapes:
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

        pre_out_r = torch.empty_like(pre_in)
        post_r, comb_r, rows_r = D.mhc_pre_delayed(
            residual, fn, sc, base, 1e-6, 1e-6, 1e-6, 2.0, 20,
            norm_weight=nw, norm_eps=1e-6, pre_mix_in=pre_in,
            pre_mix_out=pre_out_r,
        )
        post_r = post_r.reshape(M, HC)
        comb_r = comb_r.reshape(M, HC * HC)
        xq_r, s_r = per_token_quant_int8(rows_r)
        s_r = s_r.reshape(M)
        packed_r = per_token_quant_int8_pack(rows_r)

        post_e, comb_e, xq_e, s_e, rows_e = ext.mhc_pre_candidate_ext(
            residual, fn, sc, base, 1e-6, 1e-6, 1e-6, 2.0, 20,
            norm_weight=nw, norm_eps=1e-6, pre_mix_in=pre_in,
            pre_mix_out=None, quant_mode="int8",
        )
        post_ep, comb_ep, packed_e, s_ep, rows_ep, xq_ep = (
            ext.mhc_pre_candidate_ext(
                residual, fn, sc, base, 1e-6, 1e-6, 1e-6, 2.0, 20,
                norm_weight=nw, norm_eps=1e-6, pre_mix_in=pre_in,
                pre_mix_out=None, quant_mode="pack_int8",
            ))
        post_e = post_e.reshape(M, HC)
        comb_e = comb_e.reshape(M, HC * HC)
        post_ep = post_ep.reshape(M, HC)
        comb_ep = comb_ep.reshape(M, HC * HC)

        pre_out_o = torch.empty_like(pre_in)
        off = official_mhc_pre(
            residual, fn, sc, base, 1e-6, 1e-6, 1e-6, 2.0, 20,
            norm_weight=nw, norm_eps=1e-6, pre_mix_in=pre_in,
            pre_mix_out=pre_out_o, quant_mode="int8",
        )
        off_p = official_mhc_pre(
            residual, fn, sc, base, 1e-6, 1e-6, 1e-6, 2.0, 20,
            norm_weight=nw, norm_eps=1e-6, pre_mix_in=pre_in,
            pre_mix_out=None, quant_mode="pack_int8",
        )
        torch.cuda.synchronize()

        rec = {"M": M,
               "official_int8_returns": len(off),
               "official_pack_returns": len(off_p)}
        post_o = off[0].reshape(M, HC)
        comb_o = off[1].reshape(M, HC * HC)
        xq_o = off[2]
        s_o = off[3]
        post_op = off_p[0].reshape(M, HC)
        comb_op = off_p[1].reshape(M, HC * HC)
        packed_op = off_p[2]
        s_op = off_p[3]

        rec["official_vs_deployed"] = {
            "post": eq_stats(post_o, post_r, "post"),
            "comb": eq_stats(comb_o, comb_r, "comb"),
            "pre_mix_out": eq_stats(pre_out_o, pre_out_r, "pre_mix_out"),
            "int8": diff_stats_i8(xq_o, xq_r, "int8"),
            "int8_scale": diff_stats_f32(s_o, s_r, "int8_scale"),
        }
        # packed payload + embedded scale, excluding uninitialised padding
        pb_r = packed_r.view(torch.int8)[:, :5124]
        pb_o = packed_op.view(torch.int8)[:, :5124]
        # embedded FP32 scale lives at byte 5120 = float index 1280
        pack_scale_r = packed_r.view(torch.float32)[:, 1280].reshape(M)
        pack_scale_o = packed_op.view(torch.float32)[:, 1280].reshape(M)
        pack_scale_e = packed_e.view(torch.float32)[:, 1280].reshape(M)
        rec["official_vs_deployed"]["pack_payload"] = diff_stats_i8(
            pb_o, pb_r, "pack_payload")
        rec["official_vs_deployed"]["pack_scale"] = diff_stats_f32(
            pack_scale_o, pack_scale_r, "pack_scale")
        rec["official_vs_deployed"]["pack_scale_return_vs_embedded"] = (
            diff_stats_f32(s_op, pack_scale_o, "pack_scale_return_vs_embedded"))
        rec["official_vs_ext"] = {
            "int8": diff_stats_i8(xq_o, xq_e, "int8"),
            "int8_scale": diff_stats_f32(s_o, s_e, "int8_scale"),
            "pack_payload": diff_stats_i8(pb_o, packed_e.view(torch.int8)[:, :5124],
                                          "pack_payload"),
            "pack_scale": diff_stats_f32(pack_scale_o, pack_scale_e, "pack_scale"),
        }
        rec["ext_vs_deployed"] = {
            "post": eq_stats(post_e, post_r, "post"),
            "comb": eq_stats(comb_e, comb_r, "comb"),
            "int8": diff_stats_i8(xq_e, xq_r, "int8"),
            "int8_scale": diff_stats_f32(s_e, s_r, "int8_scale"),
            "pack_payload": diff_stats_i8(
                packed_e.view(torch.int8)[:, :5124], pb_r, "pack_payload"),
            "pack_scale": diff_stats_f32(pack_scale_e, pack_scale_r, "pack_scale"),
            "rows": eq_stats(rows_e, rows_r, "rows"),
        }
        rec["official_rows_exposed"] = False
        rec["official_unpacked_int8_exposed"] = False
        results["shapes"][str(M)] = rec
        print(json.dumps({str(M): {
            "official_int8_pct": rec["official_vs_deployed"]["int8"]["pct_diff"],
            "official_int8_max_lsb": rec["official_vs_deployed"]["int8"]["max_lsb"],
            "official_scale_rel": rec["official_vs_deployed"]["int8_scale"].get("max_rel"),
            "official_pack_pct": rec["official_vs_deployed"]["pack_payload"]["pct_diff"],
            "ext_bitwise": all(rec["ext_vs_deployed"][k].get("bit_equal", False)
                               for k in ("post", "comb", "rows"))
                          and rec["ext_vs_deployed"]["int8"]["n_diff"] == 0
                          and rec["ext_vs_deployed"]["pack_payload"]["n_diff"] == 0,
        }}), flush=True)
        del residual, fn, nw, pre_in, post_r, comb_r, rows_r, xq_r, s_r
        del packed_r, post_e, comb_e, xq_e, rows_e, post_ep, comb_ep
        del packed_e, rows_ep, xq_ep, pre_out_o, pre_out_r, off, off_p
        torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(results, open(args.out, "w"), indent=2, default=str)
    print("WROTE", args.out)


if __name__ == "__main__":
    raise SystemExit(main())
