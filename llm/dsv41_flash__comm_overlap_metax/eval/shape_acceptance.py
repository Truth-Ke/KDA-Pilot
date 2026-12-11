#!/usr/bin/env python3
"""Per-shape operator-level acceptance from two all_reduce_perf sweeps.

Reads the deployed-baseline sweep and the candidate sweep (nccl-tests-style
logs, same sizes), and reports for every serving shape:

  - operator speedup  = base_us / candidate_us
  - regime roof       = max(launch_floor_us, ring_bytes / bw)
      ring_bytes      = 2*(N-1)/N * payload_bytes (ring-equivalent traffic)
      The launch floor dominates for small messages; the bandwidth roof
      dominates above ~254 KB at N=8 / 50 GB/s.
  - util_pct          = 100 * roof_us / candidate_us
  - accept_70/85      = candidate_us <= roof_us/0.70 (0.85)
  - regressed         = speedup < 1.0 (no unguarded shape may regress)

Usage:
  python3 eval/shape_acceptance.py \
      --base runs/run_dev_mccl/slot/base_sweep/base_sweep.log \
      --cand runs/run_dev_mccl/slot/win_sweep/win_sweep.log \
      --out docs/shape_acceptance.csv [--launch-floor-us 8.9] [--bw-gbps 50]

Exit code 0 on success, 2 when the two logs share no sizes.
"""

from __future__ import annotations

import argparse
import csv
import sys

from parse_mccl_bench import parse


def load_sweep(path):
    rows = parse(path)
    if not rows:
        raise SystemExit(f"no result rows parsed from {path}")
    return {r["size_bytes"]: r for r in rows}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="deployed-baseline sweep log")
    ap.add_argument("--cand", required=True, help="candidate sweep log")
    ap.add_argument("--out", required=True, help="CSV output path")
    ap.add_argument("--launch-floor-us", type=float, default=8.9)
    ap.add_argument("--bw-gbps", type=float, default=50.0,
                    help="achievable one-direction PCIe bandwidth (GB/s)")
    ap.add_argument("--ranks", type=int, default=8)
    ap.add_argument("--regress-tol", type=float, default=1.0,
                    help="flag speedup below this (default: any slowdown)")
    args = ap.parse_args(argv)

    base = load_sweep(args.base)
    cand = load_sweep(args.cand)
    sizes = sorted(set(base) & set(cand))
    if not sizes:
        raise SystemExit("baseline and candidate logs share no message sizes")

    n = args.ranks
    ring_factor = 2.0 * (n - 1) / n
    keys = ["size_bytes", "base_us", "cand_us", "speedup", "ring_bytes",
            "bw_time_us", "launch_floor_us", "roof_us", "regime", "util_pct",
            "floor70_us", "target85_us", "accept_70", "accept_85", "regressed"]
    out_rows = []
    for s in sizes:
        b = base[s]["time_us"]
        c = cand[s]["time_us"]
        ring_bytes = ring_factor * s
        bw_time = ring_bytes / (args.bw_gbps * 1e9) * 1e6
        if bw_time >= args.launch_floor_us:
            roof, regime = bw_time, "bandwidth"
        else:
            roof, regime = args.launch_floor_us, "launch-floor"
        speedup = b / c if c else float("inf")
        row = {
            "size_bytes": s,
            "base_us": round(b, 3),
            "cand_us": round(c, 3),
            "speedup": round(speedup, 4),
            "ring_bytes": int(round(ring_bytes)),
            "bw_time_us": round(bw_time, 3),
            "launch_floor_us": args.launch_floor_us,
            "roof_us": round(roof, 3),
            "regime": regime,
            "util_pct": round(100.0 * roof / c, 2),
            "floor70_us": round(roof / 0.70, 3),
            "target85_us": round(roof / 0.85, 3),
            "accept_70": c <= roof / 0.70,
            "accept_85": c <= roof / 0.85,
            "regressed": speedup < args.regress_tol,
        }
        out_rows.append(row)

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(out_rows)

    print(f"{'size':>9} {'base_us':>8} {'cand_us':>8} {'x':>6} "
          f"{'roof_us':>7} {'regime':>12} {'util%':>7} {'70%':>5} {'85%':>5} {'regr':>5}")
    for r in out_rows:
        print(f"{r['size_bytes']:>9} {r['base_us']:>8.2f} {r['cand_us']:>8.2f} "
              f"{r['speedup']:>6.3f} {r['roof_us']:>7.2f} {r['regime']:>12} "
              f"{r['util_pct']:>7.1f} {str(r['accept_70']):>5} "
              f"{str(r['accept_85']):>5} {str(r['regressed']):>5}")

    n70 = sum(r["accept_70"] for r in out_rows)
    n85 = sum(r["accept_85"] for r in out_rows)
    reg = [r["size_bytes"] for r in out_rows if r["regressed"]]
    print(f"\nshapes={len(out_rows)} pass70={n70} pass85={n85} "
          f"regressed={reg if reg else 'none'}")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
