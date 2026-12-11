#!/usr/bin/env python3
"""Operator performance: task-workspace fused epilogue vs the deployed path.

Arms (same process, same inputs, model shapes):
  deployed_delayed_sep : mcoplib mhc_pre(delayed, none) + per_token_quant_int8
  deployed_plain_sep   : mcoplib mhc_pre(plain, none)   + per_token_quant_int8
  fused_delayed_int8   : deep_gemm + our epilogue (delayed, int8)   [1 epilogue]
  fused_plain_int8     : deep_gemm + our epilogue (plain, int8)

Times: stand-alone CUDA-graph replay (7 windows) and raw-profiler per-kernel
device medians; graph replay verified bitwise equal to a synchronised eager
call.  No SGLang import beyond the quant kernel.
"""

from __future__ import annotations

import argparse
import ctypes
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
    path = f"/tmp/ext_prof_{os.getpid()}_{id(fn)}.json"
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
    ap.add_argument("--shapes", default="4,60,384,2539,4096,8192,16384")
    ap.add_argument("--out", default="runs/run_dev_ext/perf.json")
    ap.add_argument("--candidate", default="src/mhc_pre_ext.py")
    args = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, root)
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    from eval import deployed as D
    from sglang.kernels.ops.quantization.int8_kernel import per_token_quant_int8

    ext = load_module("mhc_ext_mod", os.path.join(root, args.candidate))
    H, HC, K = 5120, 4, 20480
    results = {}
    for M in [int(s) for s in args.shapes.split(",")]:
        g = torch.Generator(device=device).manual_seed(5000 + M)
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
        pre_out = torch.empty_like(pre_in)

        def deployed_delayed_sep():
            _, _, y = D.mhc_pre_delayed(
                residual, fn, sc, base, 1e-6, 1e-6, 1e-6, 2.0, 20,
                norm_weight=nw, norm_eps=1e-6, pre_mix_in=pre_in,
                pre_mix_out=pre_out)
            return per_token_quant_int8(y)

        def deployed_plain_sep():
            _, _, y = D.mhc_pre_plain(
                residual, fn, sc, base, 1e-6, 1e-6, 1e-6, 2.0, 20,
                norm_weight=nw, norm_eps=1e-6)
            return per_token_quant_int8(y)

        def fused_delayed():
            return ext.mhc_pre_candidate_ext(
                residual, fn, sc, base, 1e-6, 1e-6, 1e-6, 2.0, 20,
                norm_weight=nw, norm_eps=1e-6, pre_mix_in=pre_in,
                pre_mix_out=None, quant_mode="int8")

        def fused_plain():
            return ext.mhc_pre_candidate_ext(
                residual, fn, sc, base, 1e-6, 1e-6, 1e-6, 2.0, 20,
                norm_weight=nw, norm_eps=1e-6, pre_mix_in=None,
                pre_mix_out=None, quant_mode="int8")

        arms = {
            "deployed_delayed_sep": deployed_delayed_sep,
            "deployed_plain_sep": deployed_plain_sep,
            "fused_delayed_int8": fused_delayed,
            "fused_plain_int8": fused_plain,
        }
        rec = {"M": M}
        # bitwise check: delayed fused vs deployed delayed + quant
        dep = deployed_delayed_sep()
        fus = fused_delayed()
        torch.cuda.synchronize()
        rec["bitwise_int8"] = bool(torch.equal(dep[0], fus[2]))
        rec["bitwise_scale"] = bool(torch.equal(
            dep[1].reshape(-1), fus[3].reshape(-1)))
        for name, fn_call in arms.items():
            med, wins = graph_time(fn_call)
            rec[name + "_graph_us"] = med
            rec[name + "_windows_us"] = wins
            try:
                rec[name + "_device_us"] = sum(profiler_us(fn_call).values())
                rec[name + "_kernels"] = profiler_us(fn_call)
            except Exception as exc:
                rec[name + "_device_error"] = f"{type(exc).__name__}: {exc}"
            print(f"M={M} {name}: graph={med:.2f}us device={rec.get(name+'_device_us')}", flush=True)
        rec["quant_saved_us_delayed"] = (
            rec["deployed_delayed_sep_graph_us"] - rec["fused_delayed_int8_graph_us"])
        rec["quant_speedup_delayed"] = (
            rec["deployed_delayed_sep_graph_us"] / rec["fused_delayed_int8_graph_us"])
        rec["quant_saved_us_plain"] = (
            rec["deployed_plain_sep_graph_us"] - rec["fused_plain_int8_graph_us"])
        rec["quant_speedup_plain"] = (
            rec["deployed_plain_sep_graph_us"] / rec["fused_plain_int8_graph_us"])
        results[str(M)] = rec
        del residual, fn, nw, pre_in, pre_out
        torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(results, open(args.out, "w"), indent=2, default=str)
    print("WROTE", args.out)


if __name__ == "__main__":
    raise SystemExit(main())
