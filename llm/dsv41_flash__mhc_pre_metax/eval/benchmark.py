"""In-process ABBA benchmark: baseline vs candidate, per workload.

Both arms run in one process on one device, with the same inputs and a shared
burst.  Timing is device-event based and synchronized at every window boundary.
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
CALIB_TARGET_MS = 8.0
AA_THRESHOLD_PCT = 3.0
ABBA_GROUPS = 9


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_module(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def clock_mhz(device_index: int = 0):
    try:
        out = subprocess.run(
            ["mx-smi", "--show-clock"], capture_output=True, text=True, timeout=15
        ).stdout
        m = re.search(
            rf"GPU#{device_index}\s.*?XCORE\s*:\s*(\d+)\s*MHz", out, re.S
        )
        return float(m.group(1)) if m else None
    except Exception:
        return None


def one_window(fn, burst: int) -> float:
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(burst):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e)


def calibrate(fn, floor_ms: float = CALIB_TARGET_MS) -> int:
    burst = 8
    while burst <= 8192:
        fn()
        torch.cuda.synchronize()
        if one_window(fn, burst) >= floor_ms:
            return burst
        burst *= 2
    return 8192


def median(xs):
    return sorted(xs)[len(xs) // 2]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", default="src/candidate.py")
    ap.add_argument(
        "--baseline-module",
        default=os.path.join(HERE, "baseline.py"),
        help="baseline callable module (default: the frozen harness baseline)",
    )
    ap.add_argument("--run-id", default="run_dev_bench")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cases", default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--groups", type=int, default=ABBA_GROUPS)
    args = ap.parse_args()

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    dev = int(os.environ.get("KDA_DEVICE", "0"))
    base_mod = load_module("baseline_mod", args.baseline_module)
    cand_mod = load_module("candidate_mod", os.path.join(args.candidate))

    names = args.cases.split(",") if args.cases else C.ORDER
    workloads = []
    weighted_num = 0.0
    weighted_den = 0.0
    all_pass = True

    for case in C.case_list(names):
        inp = C.make_inputs(case)
        g = C.to_device(inp, device)
        fb = lambda: C.call(base_mod.run, g)
        fc = lambda: C.call(cand_mod.run, g)

        for _ in range(8):
            fb()
            fc()
        torch.cuda.synchronize()

        bb = calibrate(fb)
        bc = calibrate(fc)
        burst = max(bb, bc)
        fb()
        fc()
        torch.cuda.synchronize()

        clock_before = clock_mhz(dev)
        groups = []
        for gi in range(args.groups + 1):
            one_window(fb, burst)
            a1 = one_window(fb, burst)
            b1 = one_window(fc, burst)
            b2 = one_window(fc, burst)
            a2 = one_window(fb, burst)
            if gi > 0:
                groups.append((a1, b1, b2, a2))
        clock_after = clock_mhz(dev)

        wb = [x for grp in groups for x in (grp[0], grp[3])]
        wc = [x for grp in groups for x in (grp[1], grp[2])]
        aa_b = median(
            [abs(a1 - a2) / ((a1 + a2) / 2) * 100 for a1, _, _, a2 in groups]
        )
        aa_c = median(
            [abs(b1 - b2) / ((b1 + b2) / 2) * 100 for _, b1, b2, _ in groups]
        )
        aa = max(aa_b, aa_c)
        mb, mc = median(wb), median(wc)
        speedup = mb / mc
        valid = (
            aa <= AA_THRESHOLD_PCT
            and min(wb) >= WINDOW_FLOOR_MS
            and min(wc) >= WINDOW_FLOOR_MS
        )
        observed = float(case["weight"]) > 0
        ok_case = valid and (
            speedup >= 1.05 if observed else speedup >= 1.0 - aa / 100.0
        )
        all_pass = all_pass and ok_case
        weighted_num += float(case["weight"]) * (mb / burst)
        weighted_den += float(case["weight"]) * (mc / burst)

        rec = {
            "name": case["name"],
            "M": int(case["M"]),
            "role": case["role"],
            "weight": float(case["weight"]),
            "burst": burst,
            "burst_baseline_min": bb,
            "burst_candidate_min": bc,
            "abba_groups": len(groups),
            "window_ms": wc,
            "baseline_window_ms": wb,
            "samples": [x / burst for x in wc],
            "baseline_samples": [x / burst for x in wb],
            "median_ms": mc / burst,
            "min_ms": min(wc) / burst,
            "max_ms": max(wc) / burst,
            "baseline_median_ms": mb / burst,
            "baseline_min_ms": min(wb) / burst,
            "baseline_max_ms": max(wb) / burst,
            "speedup": speedup,
            "aa_measured_pct": aa,
            "aa_baseline_pct": aa_b,
            "aa_candidate_pct": aa_c,
            "aa_threshold_pct": AA_THRESHOLD_PCT,
            "aa_estimator": "legacy-window-pair",
            "kernel_launches_per_call": {
                "candidate": int(getattr(cand_mod, "LAUNCHES", 1)),
                "baseline": 2,
            },
            "clock_before_mhz": clock_before,
            "clock_after_mhz": clock_after,
            "valid": bool(valid),
            "ok": bool(ok_case),
        }
        workloads.append(rec)
        print(
            f"{case['name']:>14} M={case['M']:>5} "
            f"base={rec['baseline_median_ms']*1e3:9.3f}us "
            f"cand={rec['median_ms']*1e3:9.3f}us "
            f"x{speedup:6.3f} AA={aa:5.2f}% valid={valid} ok={ok_case}"
        )

    weighted = weighted_num / weighted_den if weighted_den else 0.0
    p = torch.cuda.get_device_properties(0)
    doc = {
        "run_id": args.run_id,
        "candidate_id": os.environ.get("CANDIDATE_ID", "candidate_000"),
        "unit": "ms",
        "baseline_class": getattr(base_mod, "BASELINE_CLASS", "library-baseline"),
        "comparison": (
            "in-process ABBA; baseline "
            + str(getattr(base_mod, "BASELINE_CLASS", "library-baseline"))
            + " vs fused Triton plain-mode candidate; same device, same "
            "tensors, shared burst"
        ),
        "source_sha256": sha256(os.path.join(args.candidate)),
        "weighted_speedup": weighted,
        "all_cases_pass": bool(all_pass),
        "device": {
            "visibility": f"CUDA_VISIBLE_DEVICES={dev}",
            "physical_index": dev,
            "pci_bus_id": str(getattr(p, "pci_bus_id", "")),
            "model": p.name,
        },
        "workloads": workloads,
        "environment": {
            "device": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "python": sys.version.split()[0],
        },
        "baseline": base_mod.describe(),
        "note": (
            "GPU 1 is co-resident with an idle SGLang server that holds memory "
            "but reports 0% GPU utilization. The runner records clock and "
            "window data; a busy GPU invalidates the measurement."
        ),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(doc, f, indent=2)
    print("weighted", weighted, "all_cases_pass", all_pass)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
