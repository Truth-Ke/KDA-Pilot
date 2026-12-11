#!/usr/bin/env python3
"""Bitwise + performance validation of the task-workspace mHC post kernel."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import statistics
import sys

import torch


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


def graph_time(runner, windows=7, target_us=2000.0):
    runner()
    torch.cuda.synchronize()
    probe = evwin(runner, 5)
    reps = max(5, min(4000, int(round(target_us / max(probe, 1e-9)))))
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        out = runner()
    torch.cuda.synchronize()
    wins = [evwin(gr.replay, reps) for _ in range(windows)]
    del gr, out
    return statistics.median(wins), wins


def profiler_us(fn, iters=10):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        for _ in range(iters):
            fn()
    torch.cuda.synchronize()
    path = f"/tmp/post_prof_{os.getpid()}_{id(fn)}.json"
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
    ap.add_argument("--shapes", default="4,60,128,384,1024,2539,4096,8192,16384")
    ap.add_argument("--out", default="runs/run_dev_post/post.json")
    ap.add_argument("--candidate", default="src/mhc_pre_ext.py")
    args = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, root)
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    spec = importlib.util.spec_from_file_location(
        "mhc_ext_mod", os.path.join(root, args.candidate))
    ext = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ext)
    from mcoplib.tilelang_mhc_post import mhc_post as deployed_post

    H, HC = 5120, 4
    results = {}
    for M in [int(s) for s in args.shapes.split(",")]:
        g = torch.Generator(device=device).manual_seed(6000 + M)
        x = torch.randn(M, H, generator=g, device=device).to(
            torch.bfloat16).contiguous()
        residual = torch.randn(M, HC, H, generator=g, device=device).to(
            torch.bfloat16).contiguous()
        post_mix = (torch.rand(M, HC, 1, generator=g, device=device) * 1.5
                    ).float().contiguous()
        comb = (torch.rand(M, HC, HC, generator=g, device=device)
                ).float().contiguous()

        ref = deployed_post(x, residual, post_mix, comb)
        ours = ext.mhc_post_candidate(x, residual, post_mix, comb)
        torch.cuda.synchronize()
        bit = bool(torch.equal(ref, ours))
        diff = float((ref.float() - ours.float()).abs().max().item()) if not bit else 0.0
        ndiff = int((ref != ours).sum().item()) if not bit else 0

        def dep_call():
            return deployed_post(x, residual, post_mix, comb)

        def our_call():
            return ext.mhc_post_candidate(x, residual, post_mix, comb)

        med_d, _ = graph_time(dep_call)
        med_o, _ = graph_time(our_call)
        dev_d = sum(profiler_us(dep_call).values())
        dev_o = sum(profiler_us(our_call).values())
        rec = {
            "M": M, "bitwise": bit, "n_diff": ndiff, "max_abs": diff,
            "deployed_graph_us": med_d, "ours_graph_us": med_o,
            "deployed_device_us": dev_d, "ours_device_us": dev_o,
            "speedup_graph": med_d / med_o, "speedup_device": dev_d / dev_o,
        }
        results[str(M)] = rec
        print(json.dumps({str(M): rec}), flush=True)
        del x, residual, post_mix, comb, ref, ours
        torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(results, open(args.out, "w"), indent=2, default=str)
    print("WROTE", args.out)


if __name__ == "__main__":
    raise SystemExit(main())
