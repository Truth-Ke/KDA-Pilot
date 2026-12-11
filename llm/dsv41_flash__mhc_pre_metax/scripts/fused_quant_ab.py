#!/usr/bin/env python3
"""Fused INT8 epilogue vs the deployed separate quant, bitwise + timing.

Deployed env-off path (both flags unset):
    mhc_pre(quant_mode="none") -> bf16 layer_input
    per_token_quant_int8(layer_input)            # attn input (int8)
    per_token_quant_int8_pack(layer_input)       # MoE dispatch (packed)

Env-gated fused path (MX_ENABLE_FUSE_RMSNORM_QUANT=1) inside the same callable:
    mhc_pre(quant_mode="int8"|"pack_int8") -> int8/packed output + scale

Gates (user directive 2026-12-10): post/quant bitwise, norm <= 1 ULP; if not
bitwise the default is REJECT / keep env OFF.  Also records the operator-level
time saved by dropping the separate quant launch.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import statistics
import sys

import torch


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def evwin(runner, reps):
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    runner()
    torch.cuda.synchronize()
    s.record()
    for _ in range(reps):
        runner()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / reps * 1000.0


def graph_time(runner, target_us=2000.0, windows=5):
    runner()
    torch.cuda.synchronize()
    probe = evwin(runner, 5)
    reps = max(5, min(4000, int(round(target_us / max(probe, 1e-9)))))
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        out = runner()
    torch.cuda.synchronize()
    wins = [evwin(gr.replay, reps) for _ in range(windows)]
    del gr
    return statistics.median(wins), wins, out


def diff_int8(a, b):
    a = a.to(torch.int16).flatten()
    b = b.to(torch.int16).flatten()
    d = (a - b).abs()
    return {
        "bit_equal": bool(torch.equal(a, b)),
        "n": int(a.numel()),
        "n_diff": int((d != 0).sum().item()),
        "diff_pct": float((d != 0).float().mean().item() * 100),
        "max_abs": int(d.max().item()),
    }


def diff_f32(a, b):
    a = a.float().flatten()
    b = b.float().flatten()
    d = (a - b).abs()
    same = torch.equal(a, b)
    denom = b.abs().clamp_min(1e-30)
    return {
        "bit_equal": bool(same),
        "max_abs": float(d.max().item()),
        "max_rel": float((d / denom).max().item()),
        "n_diff": int((d != 0).sum().item()),
        "n": int(d.numel()),
    }


def ulp_diff(a, b):
    """bitwise ordered-int distance for same-dtype float tensors."""
    a = a.contiguous().view(torch.int32).to(torch.int64)
    b = b.contiguous().view(torch.int32).to(torch.int64)
    a = torch.where(a < 0, 0x80000000 - a, a)
    b = torch.where(b < 0, 0x80000000 - b, b)
    d = (a - b).abs()
    return {
        "max_ulp": int(d.max().item()),
        "n_diff": int((d != 0).sum().item()),
        "n": int(d.numel()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", default="4,60,2539")
    ap.add_argument("--out", default="runs/run_dev_quant/fused_quant_ab.json")
    args = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, root)
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    from eval import deployed as D
    from sglang.kernels.ops.quantization.int8_kernel import (
        per_token_quant_int8,
        per_token_quant_int8_pack,
    )

    H, HC, K = 5120, 4, 20480
    results = {}
    for M in [int(s) for s in args.shapes.split(",")]:
        g = torch.Generator(device=device).manual_seed(3000 + M)
        residual = torch.randn(M, HC, H, generator=g, device=device).to(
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
        pre_in = (
            torch.rand(M, HC, generator=g, device=device) * 0.8 + 0.1
        ).float().contiguous()
        pre_out = torch.empty_like(pre_in)

        def dep(delayed=False):
            kw = dict(norm_weight=nw, norm_eps=1e-6, quant_mode="none")
            if delayed:
                return D.mhc_pre_delayed(
                    residual, fn, sc, base, 1e-6, 1e-6, 1e-6, 2.0, 20,
                    pre_mix_in=pre_in, pre_mix_out=pre_out, **kw,
                )
            return D.mhc_pre_plain(
                residual, fn, sc, base, 1e-6, 1e-6, 1e-6, 2.0, 20, **kw,
            )

        # deployed separate arms (plain contract is enough: quant operates on y)
        post0, comb0, y_bf = dep(False)
        xq_sep, s_sep = per_token_quant_int8(y_bf)
        packed_sep = per_token_quant_int8_pack(y_bf)
        torch.cuda.synchronize()

        # fused epilogue arms.  The installed mcoplib (0.4.15+g28d5782)
        # returns (post, comb, layer_input, scale) for both modes; it does not
        # expose the BF16 norm output / unpacked int8 the deployed model code
        # expects (5/6 returns).  Record the arity mismatch, then compare what
        # the installed build does provide.
        r_int8 = D.mhc_pre_plain(
            residual, fn, sc, base, 1e-6, 1e-6, 1e-6, 2.0, 20,
            norm_weight=nw, norm_eps=1e-6, quant_mode="int8",
        )
        post_i, comb_i, xq_f, s_f = r_int8[:4]
        r_pack = D.mhc_pre_plain(
            residual, fn, sc, base, 1e-6, 1e-6, 1e-6, 2.0, 20,
            norm_weight=nw, norm_eps=1e-6, quant_mode="pack_int8",
        )
        post_p, comb_p, packed_f, s_f2 = r_pack[:4]
        torch.cuda.synchronize()

        # unpack the fused packed row: int8 bytes in the first Hidden bytes,
        # raw fp32 scale at byte offset Hidden.
        packed_bytes = packed_f.view(torch.int8)
        xq_from_pack = packed_bytes[:, :H].contiguous()
        s_from_pack = (
            packed_bytes[:, H : H + 4].contiguous().view(torch.float32).squeeze(-1)
        )
        model_int8_ok = len(r_int8) - 3 == 2   # model does: scale, rows = extras
        model_pack_ok = len(r_pack) - 3 == 3   # model does: scale, rows, int8_rows = extras

        rec = {
            "M": M,
            "int8_vs_separate": diff_int8(xq_f, xq_sep),
            "int8_scale_vs_separate": diff_f32(s_f, s_sep.flatten()),
            "installed_int8_returns": len(r_int8),
            "installed_pack_returns": len(r_pack),
            "model_int8_contract_ok": bool(model_int8_ok),
            "model_pack_contract_ok": bool(model_pack_ok),
            "pack_vs_separate_data": diff_int8(xq_from_pack, packed_sep.view(torch.int8)[:, :H]),
            "pack_scale_embedded_vs_separate": diff_f32(
                s_from_pack, s_sep.flatten()
            ),
            "pack_scale_field_vs_separate": diff_f32(s_f2, s_sep.flatten()),
            "post_bit_equal": bool(torch.equal(post0, post_i))
            and bool(torch.equal(post0, post_p)),
            "comb_bit_equal": bool(torch.equal(comb0, comb_i))
            and bool(torch.equal(comb0, comb_p)),
        }

        # timing: 2-call deployed arm vs 1-call fused arm (plain contract)
        def sep_int8_call():
            _, _, y = dep(False)
            return per_token_quant_int8(y)

        def fused_int8_call():
            return D.mhc_pre_plain(
                residual, fn, sc, base, 1e-6, 1e-6, 1e-6, 2.0, 20,
                norm_weight=nw, norm_eps=1e-6, quant_mode="int8",
            )

        def sep_pack_call():
            _, _, y = dep(False)
            return per_token_quant_int8_pack(y)

        def fused_pack_call():
            return D.mhc_pre_plain(
                residual, fn, sc, base, 1e-6, 1e-6, 1e-6, 2.0, 20,
                norm_weight=nw, norm_eps=1e-6, quant_mode="pack_int8",
            )

        for label, f in (
            ("sep_int8", sep_int8_call),
            ("fused_int8", fused_int8_call),
            ("sep_pack", sep_pack_call),
            ("fused_pack", fused_pack_call),
        ):
            med, wins, _ = graph_time(f)
            rec[label + "_graph_us"] = med
            rec[label + "_window_us"] = wins
        rec["int8_fusion_saved_us"] = rec["sep_int8_graph_us"] - rec["fused_int8_graph_us"]
        rec["int8_fusion_speedup"] = rec["sep_int8_graph_us"] / rec["fused_int8_graph_us"]
        rec["pack_fusion_saved_us"] = rec["sep_pack_graph_us"] - rec["fused_pack_graph_us"]
        rec["pack_fusion_speedup"] = rec["sep_pack_graph_us"] / rec["fused_pack_graph_us"]

        results[str(M)] = rec
        print(json.dumps({str(M): rec}, indent=1), flush=True)
        del residual, fn, nw, pre_in, pre_out, y_bf, packed_sep, packed_f
        torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(results, open(args.out, "w"), indent=2, default=str)
    print("WROTE", args.out)


if __name__ == "__main__":
    raise SystemExit(main())
