#!/usr/bin/env python3
"""Per-kernel device time via raw torch-profiler kernel events (no schedule).

The standalone CUDA-graph replay of one call carries a measured ~16 us fixed
replay overhead on this host; production embeds the kernels in the model graph.
This script measures device-side kernel durations directly, matching the
production trace methodology.  Uses a plain profiler window and per-event
median durations (the scheduled profiler misreports per-kernel averages on
this stack).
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", default="src/candidate.py")
    ap.add_argument("--shapes", default="4,60,384,4096,16384")
    ap.add_argument("--arms", default="deployed_delayed,deployed_plain,candidate")
    ap.add_argument("--out", default="runs/run_dev_profile/device_times.json")
    ap.add_argument("--iters", type=int, default=10)
    args = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, root)
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    from eval import deployed as D

    cand = load_module("candidate_mod", os.path.join(root, args.candidate))
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    shapes = [int(s) for s in args.shapes.split(",") if s.strip()]

    H, HC, K = 5120, 4, 20480
    results = {}
    for M in shapes:
        g = torch.Generator(device=device).manual_seed(2000 + M)
        residual = torch.randn(M, HC, H, generator=g, device=device).to(
            torch.bfloat16
        ).contiguous()
        fn = (torch.randn(24, K, generator=g, device=device) * 0.02).to(
            torch.float32
        ).contiguous()
        hc_scale = torch.ones(3, dtype=torch.float32, device=device)
        hc_base = torch.zeros(24, dtype=torch.float32, device=device)
        nw = (
            (torch.randn(H, generator=g, device=device) * 0.02 + 1.0)
            .to(torch.bfloat16).contiguous()
        )
        pre_in = (
            torch.rand(M, HC, generator=g, device=device) * 0.8 + 0.1
        ).float().contiguous()
        pre_out = torch.empty_like(pre_in)

        calls = {}
        if D.available():
            calls["deployed_delayed"] = lambda: D.mhc_pre_delayed(
                residual, fn, hc_scale, hc_base, 1e-6, 1e-6, 1e-6, 2.0, 20,
                norm_weight=nw, norm_eps=1e-6, pre_mix_in=pre_in,
                pre_mix_out=pre_out,
            )
            calls["deployed_plain"] = lambda: D.mhc_pre_plain(
                residual, fn, hc_scale, hc_base, 1e-6, 1e-6, 1e-6, 2.0, 20,
                norm_weight=nw, norm_eps=1e-6,
            )
        calls["candidate"] = lambda: cand.run(
            residual, fn, hc_scale, hc_base, 1e-6, 1e-6, 1e-6, 2.0, 20,
            norm_weight=nw, norm_eps=1e-6,
        )

        rec = {}
        for name in arms:
            fn_call = calls.get(name)
            if fn_call is None:
                continue
            for _ in range(5):
                fn_call()
            torch.cuda.synchronize()
            path = f"/tmp/devprof_{name}_{M}.json"
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CUDA],
                record_shapes=False,
            ) as prof:
                for _ in range(args.iters):
                    fn_call()
            torch.cuda.synchronize()
            prof.export_chrome_trace(path)
            doc = json.load(open(path))
            per_kernel = {}
            for e in doc["traceEvents"]:
                if e.get("cat") != "kernel":
                    continue
                per_kernel.setdefault(e["name"], []).append(float(e["dur"]))
            kernels = {
                k: {
                    "count": len(v),
                    "median_us": statistics.median(v),
                    "min_us": min(v),
                    "max_us": max(v),
                }
                for k, v in per_kernel.items()
            }
            med_total = sum(v["median_us"] for v in kernels.values())
            rec[name] = {"kernels": kernels, "device_us_per_call": med_total}
            print(
                f"M={M} {name}: device_us/call={med_total:.2f}", flush=True
            )
            for k, v in sorted(
                kernels.items(), key=lambda kv: -kv[1]["median_us"]
            )[:4]:
                print(
                    f"    {v['median_us']:9.2f} us x{v['count']:>3}  {k[:100]}",
                    flush=True,
                )
        results[str(M)] = rec
        del residual, fn, pre_in, pre_out
        torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(results, open(args.out, "w"), indent=2, default=str)
    print("WROTE", args.out)


if __name__ == "__main__":
    raise SystemExit(main())
