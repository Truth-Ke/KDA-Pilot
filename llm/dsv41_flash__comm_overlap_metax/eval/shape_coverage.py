#!/usr/bin/env python3
"""Policy-12 shape coverage table from server-side #new-token counts.

Reads a service launch log (`#new-token: N` lines) and/or an explicit token
list, classifies every count against the guard's measured shapes, and prints
the coverage table required by docs/gate3_request.md §9.

The point of policy 12: benchmark request lengths are NOT service token counts
(GSP nominal 8192 is actually 8368). This tool only consumes server-side
counts.

Usage:
  python3 -I eval/shape_coverage.py --log /root/metax_sglang/launch.0522-*.log
  python3 -I eval/shape_coverage.py --tokens 8368,176,15,1
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import comm_dispatch as d  # noqa: E402


def parse_log(path):
    counts = Counter()
    pat = re.compile(r"#new-token:\s*(\d+)")
    with open(path, "r", errors="replace") as f:
        for line in f:
            m = pat.search(line)
            if m:
                counts[int(m.group(1))] += 1
    return counts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--log", help="service launch log with #new-token lines")
    ap.add_argument("--tokens", help="comma-separated server token counts")
    args = ap.parse_args(argv)

    counts = Counter()
    if args.log:
        try:
            counts.update(parse_log(args.log))
        except OSError as e:
            print(f"cannot read log: {e}", file=sys.stderr)
            return 2
    if args.tokens:
        for t in args.tokens.split(","):
            if t.strip():
                counts[int(t)] += 1
    if not counts:
        print("no token counts (use --log or --tokens)", file=sys.stderr)
        return 2

    allow = set(d.C6_MEASURED_GOOD_BYTES)
    print(f"guard allowlist (candidate-covered payloads): "
          f"{sorted(allow) or 'EMPTY'}")
    print(f"prefill payloads (always MCCL): {sorted(d.PREFILL_PAYLOAD_BYTES)}")
    print()
    print(f"{'tokens':>8} {'seen':>6} {'payload B':>14} {'phase':<14} "
          f"{'measured':<9} {'cand-covered':<12} fallback")
    for tokens, seen in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        row = d.classify_token_count(tokens)
        covered = "yes" if row["payload_bytes"] in allow else "no"
        payload = "unknown" if row["payload_bytes"] is None else str(row["payload_bytes"])
        print(f"{tokens:>8} {seen:>6} {payload:>14} "
              f"{row['phase']:<14} {str(row['measured']):<9} {covered:<12} "
              f"{row['fallback']}")
    print()
    print("Note: decode row counts and small prefill chunks share the same "
          "integer values; the runtime resolves the ambiguity by phase and "
          "falls back to MCCL for every payload not in the allowlist.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
