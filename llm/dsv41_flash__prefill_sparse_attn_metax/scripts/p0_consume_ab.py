"""P0 A/B: prefill consume `topk_among_blocks` torch vs SGLANG_OPT_DSV4_CAND_TOPK_JIT.

Shape set from the 0.5.22 production trace (EXTEND steps bs=1 toks=176 and
bs=14 toks=2539): 60 calls of `aten::topk([rows, 8368|8384], k=512,
sorted=False)`, rows 176..188, one call per (request, tile). The 0.5.21
profile reported the same family as 56 calls (report §12.9).

Each "call" replicates `_consume_tile_blocks`' inner body:
    pos = topk_among_blocks(scores, lens, blocks, k=512, block_size=8)
    out = torch.where(pos >= 0, pos + starts, -1).to(torch.int32)

Modes:
  --smoke : one small case, correctness only (+ one timing pass if --time)
  --full  : full shape set, correctness + stats + timing + JSON

Env is toggled in-process via envs.SGLANG_OPT_DSV4_CAND_TOPK_JIT.override(),
which writes os.environ and is read dynamically by EnvField.get().
"""
import argparse
import json
import os
import statistics
import sys
import time

import torch

from sglang.srt.environ import envs
from sglang.kernels.ops.attention.dsv4.candidate_blocks import (
    _CAND_TOPK_STATS,
    topk_among_blocks,
)

K = 512
BLOCK = 8

# (rows, score width, call count) from the production trace, two EXTEND steps.
TRACE_SHAPES = [
    (176, 8368, 4),
    (176, 8384, 4),
    (178, 8384, 12),
    (179, 8384, 8),
    (181, 8384, 16),
    (184, 8384, 4),
    (187, 8384, 4),
    (188, 8384, 8),
]

# 0.5.21-profile-equivalent subset: the bs=14 step's 56 calls, all width 8384
# (the bs=1 step's 4 calls at width 8368 are excluded; report §12.9 says 56).
REPORT56_SHAPES = [s for s in TRACE_SHAPES if s[1] == 8384]

# Edge shapes for the dispatch-threshold sweep (count 1 each): tiny rows /
# widths where k > flat_width, up to the deployed long shape.
EDGE_SHAPES = [
    (1, 8, 1),
    (1, 64, 1),
    (4, 64, 1),
    (8, 512, 1),
    (16, 1024, 1),
    (32, 2048, 1),
    (64, 4096, 1),
    (1, 8384, 1),
    (4, 8384, 1),
    (181, 8384, 1),
]


def build_case(rows, width, seed):
    dev = "cuda"
    g = torch.Generator(device="cpu").manual_seed(seed)
    scores = torch.randn(rows, width, generator=g).float().cuda()
    # causal ramp: the last `rows` positions of the window see increasing context
    lens = (width - rows + 1 + torch.arange(rows, dtype=torch.int32)).to(dev)
    n = width // BLOCK
    blocks = torch.argsort(torch.rand(rows, n, generator=g), dim=-1).to(torch.int32).cuda()
    starts = torch.arange(rows, dtype=torch.int32).to(dev)
    out = torch.empty(rows, K, dtype=torch.int32, device=dev)
    return dict(rows=rows, width=width, scores=scores, lens=lens,
                blocks=blocks, starts=starts, out=out)


def call(case):
    pos = topk_among_blocks(case["scores"], case["lens"], case["blocks"], K,
                            block_size=BLOCK)
    case["out"].copy_(
        torch.where(pos >= 0, pos + case["starts"][:, None], -1).to(torch.int32)
    )
    return pos


def set_equal(a, b):
    a = a[a >= 0]
    b = b[b >= 0]
    if a.numel() != b.numel():
        return False, int(a.numel()), int(b.numel())
    return bool(torch.equal(torch.sort(a).values, torch.sort(b).values)), int(a.numel()), int(b.numel())


def zero_stats():
    for key in _CAND_TOPK_STATS:
        _CAND_TOPK_STATS[key] = 0


def stats():
    return dict(_CAND_TOPK_STATS)


def correctness(cases, check_nan=False):
    out = {"cases": [], "all_equal": True}
    for case in cases:
        with envs.SGLANG_OPT_DSV4_CAND_TOPK_JIT.override(False):
            pos_t = topk_among_blocks(case["scores"], case["lens"], case["blocks"],
                                      K, block_size=BLOCK)
        with envs.SGLANG_OPT_DSV4_CAND_TOPK_JIT.override(True):
            pos_j = topk_among_blocks(case["scores"], case["lens"], case["blocks"],
                                      K, block_size=BLOCK)
        eq, nt, nj = set_equal(pos_t, pos_j)
        # per-row scan: every row's valid-position set must match
        bad_rows = 0
        for r in range(case["rows"]):
            e, _, _ = set_equal(pos_t[r], pos_j[r])
            if not e:
                bad_rows += 1
        rec = {"rows": case["rows"], "width": case["width"],
               "equal": eq, "bad_rows": bad_rows,
               "valid_torch": nt, "valid_jit": nj}
        out["cases"].append(rec)
        out["all_equal"] &= eq and bad_rows == 0
        print(f"CORRECT rows={case['rows']} width={case['width']} equal={eq} "
              f"bad_rows={bad_rows} valid={nt}/{nj}", flush=True)
    return out


def run_pass(cases):
    for case in cases:
        call(case)


def timed(cases, flag, repeats=3):
    with envs.SGLANG_OPT_DSV4_CAND_TOPK_JIT.override(flag):
        # warmup
        for _ in range(2):
            run_pass(cases)
        torch.cuda.synchronize()
        # profiler pass: self CPU and device time
        zero_stats()
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU,
                        torch.profiler.ProfilerActivity.CUDA]
        ) as prof:
            run_pass(cases)
            torch.cuda.synchronize()
        stat = stats()
        keys = prof.key_averages()
        cpu_self = sum(e.self_cpu_time_total for e in keys)
        dev_total = sum(e.device_time_total for e in keys)
        dev_top = sorted(
            ((e.device_time_total, e.key) for e in keys if e.device_time_total > 0),
            reverse=True,
        )[:8]
        cpu_top = sorted(
            ((e.self_cpu_time_total, e.key) for e in keys if e.self_cpu_time_total > 0),
            reverse=True,
        )[:10]
        # back-to-back wall passes
        walls = []
        for _ in range(repeats):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            run_pass(cases)
            t1 = time.perf_counter()
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            walls.append({"cpu_launch_ms": (t1 - t0) * 1e3,
                          "wall_ms": (t2 - t0) * 1e3})
        # per-call isolated CPU + GPU event times (one pass)
        cpu_us, gpu_us, samples = [], [], []
        for case in cases:
            torch.cuda.synchronize()
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            t0 = time.perf_counter()
            s.record()
            call(case)
            e.record()
            t1 = time.perf_counter()
            torch.cuda.synchronize()
            cpu_us.append((t1 - t0) * 1e6)
            gpu_us.append(s.elapsed_time(e) * 1e3)
            samples.append({"rows": case["rows"], "width": case["width"],
                            "cpu_us": cpu_us[-1], "gpu_us": gpu_us[-1]})
        stat_after = stats()
    return {
        "flag": bool(flag),
        "stats": stat_after,
        "profiler": {
            "cpu_self_ms": cpu_self / 1e3,
            "device_ms": dev_total / 1e3,
            "device_top": [{"us": us, "kernel": k[:120]} for us, k in dev_top],
            "cpu_top": [{"ms": ms / 1e3, "op": k[:120]} for ms, k in cpu_top],
        },
        "wall_passes": walls,
        "per_call": {
            "cpu_us_median": statistics.median(cpu_us),
            "cpu_us_sum": sum(cpu_us),
            "gpu_us_median": statistics.median(gpu_us),
            "gpu_us_sum": sum(gpu_us),
            "samples": samples,
        },
    }


def per_shape_table(runs):
    import collections
    groups = collections.defaultdict(lambda: collections.defaultdict(list))
    for name in ("torch", "jit"):
        for s in runs[name]["per_call"]["samples"]:
            groups[(s["rows"], s["width"])][name].append((s["cpu_us"], s["gpu_us"]))
    table = {}
    for (rows, width), g in sorted(groups.items()):
        rec = {}
        for name in ("torch", "jit"):
            v = g.get(name, [])
            if not v:
                continue
            rec[name] = {
                "n": len(v),
                "cpu_us_med": statistics.median(x[0] for x in v),
                "gpu_us_med": statistics.median(x[1] for x in v),
            }
        if "torch" in rec and "jit" in rec:
            rec["cpu_ratio"] = rec["torch"]["cpu_us_med"] / max(rec["jit"]["cpu_us_med"], 1e-9)
            rec["gpu_ratio"] = rec["torch"]["gpu_us_med"] / max(rec["jit"]["gpu_us_med"], 1e-9)
        table[f"{rows}x{width}"] = rec
    return table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--edge", action="store_true")
    ap.add_argument("--nan", action="store_true")
    ap.add_argument("--shapes", choices=["trace60", "report56"], default="trace60")
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    print("torch", torch.__version__, "device", torch.cuda.get_device_name(0),
          "cc", torch.cuda.get_device_capability(0), flush=True)
    print("env SGLANG_OPT_DSV4_CAND_TOPK_JIT =",
          envs.SGLANG_OPT_DSV4_CAND_TOPK_JIT.get(), flush=True)

    if args.nan:
        case = build_case(8, 1024, 7)
        case["scores"][0, 10] = float("nan")
        case["scores"][3, 200] = float("nan")
        case["scores"][7, 900] = float("nan")
        with envs.SGLANG_OPT_DSV4_CAND_TOPK_JIT.override(False):
            pt = topk_among_blocks(case["scores"], case["lens"], case["blocks"],
                                   K, block_size=BLOCK)
        with envs.SGLANG_OPT_DSV4_CAND_TOPK_JIT.override(True):
            pj = topk_among_blocks(case["scores"], case["lens"], case["blocks"],
                                   K, block_size=BLOCK)
        nan_rows = [0, 3, 7]
        ok = True
        for r in nan_rows:
            e, _, _ = set_equal(pt[r], pj[r])
            ok &= e
            print(f"NAN row={r} equal={e} torch_nan_positions="
                  f"{pt[r][pt[r] >= 0].tolist()[:4]}", flush=True)
        print("NAN all_equal:", ok, flush=True)
        return 0 if ok else 1

    if args.smoke:
        cases = [build_case(8, 1024, 1), build_case(181, 8384, 2)]
        corr = correctness(cases)
        print("SMOKE correct:", corr["all_equal"], flush=True)
        return 0 if corr["all_equal"] else 1

    shapes = EDGE_SHAPES if args.edge else (
        REPORT56_SHAPES if args.shapes == "report56" else TRACE_SHAPES)
    cases = []
    for i, (rows, width, count) in enumerate(shapes):
        cases.extend([build_case(rows, width, 100 + i)] * count)
    print(f"cases: {len(cases)} calls over {len(shapes)} shapes", flush=True)

    corr = correctness(cases)
    print("CORRECT all:", corr["all_equal"], flush=True)

    res = {"shape_set": ("edge" if args.edge else args.shapes), "k": K,
           "block_size": BLOCK, "shapes": shapes, "n_calls": len(cases),
           "correctness": corr, "runs": {}}
    res["runs"]["torch"] = timed(cases, False)
    print("TORCH", json.dumps(res["runs"]["torch"], indent=1), flush=True)
    res["runs"]["jit"] = timed(cases, True)
    print("JIT", json.dumps(res["runs"]["jit"], indent=1), flush=True)

    t = res["runs"]["torch"]
    j = res["runs"]["jit"]
    speedup_cpu = t["profiler"]["cpu_self_ms"] / max(j["profiler"]["cpu_self_ms"], 1e-9)
    speedup_gpu = t["profiler"]["device_ms"] / max(j["profiler"]["device_ms"], 1e-9)
    speedup_wall = (statistics.median([w["wall_ms"] for w in t["wall_passes"]]) /
                    max(statistics.median([w["wall_ms"] for w in j["wall_passes"]]), 1e-9))
    res["ratio"] = {"cpu_self": speedup_cpu, "gpu_device": speedup_gpu,
                    "wall": speedup_wall}
    res["per_shape"] = per_shape_table(res["runs"])
    print("PER_SHAPE", json.dumps(res["per_shape"], indent=1), flush=True)
    print("RATIO", json.dumps(res["ratio"], indent=1), flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)
        print("wrote", args.out, flush=True)
    return 0 if corr["all_equal"] else 1


if __name__ == "__main__":
    sys.exit(main())
