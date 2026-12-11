#!/usr/bin/env python3
"""Parse MCCL all_reduce_perf logs into CSV + acceptance metrics.

Rows come from the nccl-tests-style table:
   size  count  type  redop  root  time  algbw  busbw  #wrong  time  algbw  busbw  #wrong
The out-of-place time column is used.

Acceptance (operator-level, final rule): regime roof = measured launch floor
(default 8.9 us from the production trace's bs=1 LL call; override with
--launch-floor-us). util = floor / measured; operator speedup vs baseline =
baseline_us / candidate_us at the same size. Floor 70% (candidate <= floor/0.70),
target 85%.

Usage:
  python3 eval/parse_mccl_bench.py --log runs/.../base.log --tag base \
      --json out.json [--baseline-json base.json] [--launch-floor-us 8.9]
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys

ROW = re.compile(
    r"^\s*(\d+)\s+(\d+)\s+(\S+)\s+(\S+)\s+(\S+)\s+"
    r"([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+(\S+)\s+"
    r"([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+(\S+)\s*$"
)


def parse(path):
    rows = []
    with open(path, "r", errors="replace") as f:
        for line in f:
            m = ROW.match(line)
            if not m:
                continue
            rows.append({
                "size_bytes": int(m.group(1)),
                "count": int(m.group(2)),
                "dtype": m.group(3),
                "redop": m.group(4),
                "time_us": float(m.group(6)),
                "algbw_gbs": float(m.group(7)),
                "busbw_gbs": float(m.group(8)),
                "inplace_time_us": float(m.group(10)),
            })
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--json", required=True)
    ap.add_argument("--csv", default=None)
    ap.add_argument("--baseline-json", default=None)
    ap.add_argument("--launch-floor-us", type=float, default=8.9)
    args = ap.parse_args(argv)

    rows = parse(args.log)
    base_by_size = {}
    if args.baseline_json:
        base = json.load(open(args.baseline_json))
        base_by_size = {r["size_bytes"]: r["time_us"] for r in base["rows"]}

    for r in rows:
        r["tag"] = args.tag
        r["util_pct"] = round(100.0 * args.launch_floor_us / r["time_us"], 2)
        b = base_by_size.get(r["size_bytes"])
        r["baseline_us"] = b
        r["operator_speedup"] = round(b / r["time_us"], 4) if b else None
        r["floor_70_us"] = round(args.launch_floor_us / 0.70, 2)
        r["target_85_us"] = round(args.launch_floor_us / 0.85, 2)
        r["accept_70"] = r["time_us"] <= r["floor_70_us"]
        r["accept_85"] = r["time_us"] <= r["target_85_us"]

    doc = {
        "tag": args.tag,
        "log": args.log,
        "launch_floor_us": args.launch_floor_us,
        "floor_70_us": round(args.launch_floor_us / 0.70, 2),
        "target_85_us": round(args.launch_floor_us / 0.85, 2),
        "rows": rows,
    }
    with open(args.json, "w") as f:
        json.dump(doc, f, indent=2)
    if args.csv:
        keys = ["tag", "size_bytes", "count", "dtype", "time_us", "algbw_gbs",
                "busbw_gbs", "util_pct", "baseline_us", "operator_speedup",
                "accept_70", "accept_85"]
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
    print(f"{'size':>9} {'time_us':>9} {'util%':>7} {'speedup':>8} {'70%':>5} {'85%':>5}")
    for r in rows:
        print(f"{r['size_bytes']:>9} {r['time_us']:>9.2f} {r['util_pct']:>7.1f} "
              f"{str(r['operator_speedup']):>8} {str(r['accept_70']):>5} {str(r['accept_85']):>5}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
