#!/usr/bin/env python3
"""Device-time benchmark: fused post+next-pre prototype vs deployed sequence.

Deployed arm: mcoplib TileLang mhc_post + deployed mhc_pre(delayed, quant none)
+ separate per_token_quant_int8.
Prototype arm: post+collapse kernel + vendor projection + collapse-fed
epilogue with the fused INT8 quant.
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


def profiler_us(fn, iters=10):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    path = f"/tmp/pnp_bench_{os.getpid()}_{id(fn)}.json"
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA],
        record_shapes=False,
    ) as prof:
        for _ in range(iters):
            fn()
    torch.cuda.synchronize()
    prof.export_chrome_trace(path)
    doc = json.load(open(path))
    per = {}
    for e in doc["traceEvents"]:
        if e.get("cat") != "kernel":
            continue
        per.setdefault(e["name"], []).append(float(e["dur"]))
    return {k: statistics.median(v) for k, v in per.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", default="4,60,384,2539,4096")
    ap.add_argument("--candidate", default="src/mhc_pre_ext.py")
    ap.add_argument("--out", default="runs/post_next_pre/bench.json")
    args = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, root)
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    from mcoplib.tilelang_mhc_post import mhc_post as deployed_post
    from mcoplib.mhc import mhc_pre as deployed_pre
    from sglang.kernels.ops.quantization.int8_kernel import per_token_quant_int8

    ext = load_module("mhc_ext_mod", os.path.join(root, args.candidate))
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
        pre_out_ref = torch.empty_like(pre_next)

        def deployed_call():
            post_ref = deployed_post(x, residual, post_mix, comb)
            _, _, rows = deployed_pre(
                post_ref, fn, sc, base, 1e-6, 1e-6, 1e-6, 2.0, 20,
                norm_weight=nw, norm_eps=1e-6, pre_mix_in=pre_next,
                pre_mix_out=pre_out_ref, quant_mode="none",
            )
            return per_token_quant_int8(rows)

        def proto_call():
            return ext.mhc_post_next_pre_candidate(
                x, residual, post_mix, comb, fn, sc, base, 1e-6, 1e-6,
                1e-6, 2.0, 20, norm_weight=nw, norm_eps=1e-6,
                pre_mix_next_in=pre_next, quant_mode="int8",
            )

        def ext_call():
            post_ref = deployed_post(x, residual, post_mix, comb)
            return ext.mhc_pre_candidate_ext(
                post_ref, fn, sc, base, 1e-6, 1e-6, 1e-6, 2.0, 20,
                norm_weight=nw, norm_eps=1e-6, pre_mix_in=pre_next,
                pre_mix_out=pre_out_ref, quant_mode="int8",
            )

        dep = profiler_us(deployed_call)
        proto = profiler_us(proto_call)
        ext_only = profiler_us(ext_call)
        rec = {"M": M, "deployed": dep, "prototype": proto, "ext_only": ext_only}
        # sums: deployed family = post + big-fuse + quant; prototype family =
        # post_collapse + epilogue (projection excluded from both families)
        def sum_match(d, keys):
            return sum(v for k, v in d.items() if any(s in k for s in keys))

        rec["deployed_total_us"] = sum(dep.values())
        rec["proto_total_us"] = sum(proto.values())
        rec["ext_total_us"] = sum(ext_only.values())
        rec["deployed_family_us"] = sum_match(
            dep, ["mhc_post_", "big_fuse", "per_token_quant_int8"])
        rec["proto_family_us"] = sum_match(
            proto, ["mhc_post_collapse", "mhc_pre_epilogue"])
        rec["ext_family_us"] = sum_match(
            ext_only, ["mhc_post_", "mhc_pre_epilogue"])
        rec["speedup_total"] = (rec["deployed_total_us"] / rec["proto_total_us"]
                                if rec["proto_total_us"] else None)
        rec["speedup_family"] = (rec["deployed_family_us"] / rec["proto_family_us"]
                                 if rec["proto_family_us"] else None)
        results[str(M)] = rec
        print(json.dumps({str(M): {
            "deployed_total_us": round(rec["deployed_total_us"], 2),
            "proto_total_us": round(rec["proto_total_us"], 2),
            "ext_total_us": round(rec["ext_total_us"], 2),
            "deployed_family_us": round(rec["deployed_family_us"], 2),
            "proto_family_us": round(rec["proto_family_us"], 2),
            "ext_family_us": round(rec["ext_family_us"], 2),
            "speedup_total": round(rec["speedup_total"], 3) if rec["speedup_total"] else None,
            "speedup_family": round(rec["speedup_family"], 3) if rec["speedup_family"] else None,
        }}), flush=True)
        del residual, x, post_mix, comb, fn, nw, pre_next, pre_out_ref
        torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(results, open(args.out, "w"), indent=2, default=str)
    print("WROTE", args.out)


if __name__ == "__main__":
    raise SystemExit(main())
