"""Gate 1 operator-level A/B: deployed separate path vs fused arms.

Arms: merged (cr1-v1 as wired), empty (vendor op, torch.empty outputs),
triton (exact candidate). In-process ABBA vs the deployed pair, same inputs and
shared burst, 11 groups, 2 ms window floor, 3% A/A gate; plus CUDA-graph replay
device time per call (kernel-vs-kernel) and util_pct against the regime
reference (fused roofline 5 B/elem on the measured 1355 GB/s, or the measured
empty-launch floor for launch-bound shapes).

Acceptance (user rule): util >= 85%, or util >= 70% with speedup >= 1.05.
Guards (decode shapes) must stay within the 3% noise band.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from src import cases as C  # noqa: E402

WINDOW_FLOOR_MS = 2.0
CALIB_TARGET_MS = 40.0
AA_THRESHOLD_PCT = 3.0
GROUPS = 11
OBS_MIN_SPEEDUP = 1.05
UTIL_FLOOR = 70.0
UTIL_TARGET = 85.0


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def clock_mhz(device):
    try:
        out = subprocess.run(["mx-smi", "--show-clock"], capture_output=True,
                             text=True, timeout=30).stdout
    except Exception:
        return None
    lines = out.splitlines()
    start = None
    for i, line in enumerate(lines):
        if re.match(rf"^\s*GPU#{device}\b", line):
            start = i
            break
    if start is None:
        return None
    for line in lines[start:start + 16]:
        m = re.search(r"XCORE\s*:\s*(\d+)\s*MHz", line, re.I)
        if m:
            return float(m.group(1))
    return None


def one_window(fn, burst):
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(burst):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e)


def calibrate(fn, target_ms=CALIB_TARGET_MS):
    burst = 8
    while burst <= 16384:
        fn()
        torch.cuda.synchronize()
        if one_window(fn, burst) >= target_ms:
            return burst
        burst *= 2
    return 16384


def median(xs):
    return sorted(xs)[len(xs) // 2]


def capture(fn, k):
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(k):
            fn()
    torch.cuda.synchronize()
    return graph


def replay_window(graph, burst):
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(burst):
        graph.replay()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e)


def graph_us_per_call(fn, k, burst=8, groups=7):
    g = capture(fn, k)
    ws = [replay_window(g, burst) for _ in range(groups)]
    del g
    torch.cuda.empty_cache()
    return median(ws) / (k * burst) * 1000.0


def arm_grid(cand, arm, m, n):
    if arm == "triton":
        return cand.grid_for(n, m)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cases", default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--groups", type=int, default=GROUPS)
    args = ap.parse_args()
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    phys = int(os.environ.get("KDA_DEVICE", "0"))

    base = load("baseline_mod", os.path.join(HERE, "baseline.py"))
    cand = load("candidate_mod", os.path.join(ROOT, "src/candidate.py"))
    names = args.cases.split(",") if args.cases else C.ORDER

    workloads = []
    weighted = {a: [0.0, 0.0] for a in cand.ARMS}
    all_pass = True
    for case in [C.BY_NAME[n] for n in names]:
        inp = C.make_inputs(case)
        g = C.to_device(inp, device)
        fb = lambda: C.call(base.run, g)
        arms = {a: (lambda fn=fn: C.call(fn, g)) for a, fn in cand.ARMS.items()}
        for _ in range(8):
            fb()
            for f in arms.values():
                f()
        torch.cuda.synchronize()

        bb = calibrate(fb)
        bursts = {a: calibrate(f) for a, f in arms.items()}
        burst = max([bb] + list(bursts.values()))
        fb()
        for f in arms.values():
            f()
        torch.cuda.synchronize()

        clock_before = clock_mhz(phys)
        abba = {}
        for a, f in arms.items():
            groups = []
            for gi in range(args.groups + 1):
                one_window(fb, burst)
                a1 = one_window(fb, burst)
                b1 = one_window(f, burst)
                b2 = one_window(f, burst)
                a2 = one_window(fb, burst)
                if gi > 0:
                    groups.append((a1, b1, b2, a2))
            wb = [x for grp in groups for x in (grp[0], grp[3])]
            wa = [x for grp in groups for x in (grp[1], grp[2])]
            aa = median([abs(a1 - a2) / ((a1 + a2) / 2) * 100
                         for a1, _, _, a2 in groups])
            aa_a = median([abs(b1 - b2) / ((b1 + b2) / 2) * 100
                           for _, b1, b2, _ in groups])
            abba[a] = {
                "baseline_ms": median(wb) / burst,
                "candidate_ms": median(wa) / burst,
                "speedup": median(wb) / median(wa),
                "aa_pct": max(aa, aa_a),
                "valid": aa <= AA_THRESHOLD_PCT and min(wb) >= WINDOW_FLOOR_MS
                and min(wa) >= WINDOW_FLOOR_MS,
            }
        clock_after = clock_mhz(phys)

        k = 4 if case["M"] * C.N >= 4_000_000 else 64
        try:
            base_graph_us = graph_us_per_call(fb, k)
        except Exception as exc:
            base_graph_us = None
            print(f"graph failed {case['name']} baseline: {exc!r}", flush=True)
        rec = {"name": case["name"], "M": case["M"], "N": C.N,
               "role": case["role"], "weight": case["weight"], "burst": burst,
               "clock_before_mhz": clock_before, "clock_after_mhz": clock_after,
               "baseline_graph_us": base_graph_us, "arms": {}}
        for a, f in arms.items():
            grid = arm_grid(cand, a, case["M"], C.N)
            reg = C.regime(case["M"], grid)
            try:
                gu = graph_us_per_call(f, k)
            except Exception as exc:
                gu = None
                print(f"graph failed {case['name']} {a}: {exc!r}", flush=True)
            util = 100.0 * reg["reference_us"] / gu if gu else None
            observed = float(case["weight"]) > 0
            if observed:
                weighted[a][0] += float(case["weight"]) * abba[a]["baseline_ms"]
                weighted[a][1] += float(case["weight"]) * abba[a]["candidate_ms"]
            ok = abba[a]["valid"] and (
                (util is not None and util >= UTIL_TARGET)
                or (util is not None and util >= UTIL_FLOOR
                    and abba[a]["speedup"] >= OBS_MIN_SPEEDUP)
                if observed else abba[a]["speedup"] >= 1.0 - AA_THRESHOLD_PCT / 100.0
            )
            rec["arms"][a] = {
                "eager_speedup": abba[a]["speedup"],
                "eager_aa_pct": abba[a]["aa_pct"],
                "eager_valid": abba[a]["valid"],
                "baseline_ms": abba[a]["baseline_ms"],
                "candidate_ms": abba[a]["candidate_ms"],
                "graph_us": gu,
                "kernel_speedup": (base_graph_us / gu)
                if (gu and base_graph_us) else None,
                "grid": grid, **reg, "util_pct": util, "ok": bool(ok),
            }
            all_pass = all_pass and ok
            print(f"{case['name']:>18} {a:>7} eager x{abba[a]['speedup']:.3f} "
                  f"AA={abba[a]['aa_pct']:.2f}% graph={gu:8.2f}us "
                  f"util={util:5.1f}% ({reg['regime']}) ok={ok}", flush=True)
        workloads.append(rec)
        del g
        torch.cuda.empty_cache()

    wsum = {}
    for a, (num, den) in weighted.items():
        wsum[a] = (num / den) if den else 0.0
    doc = {
        "stage": "benchmark",
        "source_sha256": {
            "src/candidate.py": sha256(os.path.join(ROOT, "src/candidate.py")),
            "src/cases.py": sha256(os.path.join(ROOT, "src/cases.py")),
            "eval/baseline.py": sha256(os.path.join(HERE, "baseline.py")),
            "eval/benchmark.py": sha256(os.path.abspath(__file__)),
        },
        "device": {"visibility": f"CUDA_VISIBLE_DEVICES={phys}",
                   "name": torch.cuda.get_device_name(0),
                   "pci_bus_id": str(getattr(torch.cuda.get_device_properties(0),
                                             "pci_bus_id", ""))},
        "torch": torch.__version__,
        "calib_target_ms": CALIB_TARGET_MS,
        "window_floor_ms": WINDOW_FLOOR_MS,
        "aa_threshold_pct": AA_THRESHOLD_PCT,
        "groups": args.groups,
        "acceptance": {"util_floor_pct": UTIL_FLOOR,
                       "util_target_pct": UTIL_TARGET,
                       "min_speedup": OBS_MIN_SPEEDUP},
        "weighted_eager_speedup": wsum,
        "all_pass": bool(all_pass),
        "workloads": workloads,
        "baseline": base.describe(),
        "candidates": cand.describe(),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(doc, f, indent=2)
    print("weighted", wsum, "all_pass", all_pass)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
