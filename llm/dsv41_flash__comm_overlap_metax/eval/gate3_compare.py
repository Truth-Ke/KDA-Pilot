#!/usr/bin/env python3
"""Gate 3 decision from bench_e2e.json files (A/A band + paired token check).

Implements docs/gate3_request.md §1 under the 2026-12-10 23:05-23:15 rules:

- A/A noise band: band = |TPOT(B2) - TPOT(B1)| / TPOT(B1);
- candidate delta: delta = 1 - TPOT(C) / TPOT(B1) (or throughput, +delta);
- pass: delta >= 0.5% AND delta > band AND token totals match across arms
  AND QA signalled OK (--qa-ok), unless the decision run used --output-len 1
  or token-identical outputs were verified externally (--skip-token-check).

This is a CPU-only analysis tool. It never talks to the service.

Usage:
  python3 -I eval/gate3_compare.py \
      --baseline runs/gate3/x/B1/bench_e2e.json \
      --baseline2 runs/gate3/x/B2/bench_e2e.json \
      --candidate runs/gate3/x/C1/bench_e2e.json \
      --candidate2 runs/gate3/x/C2/bench_e2e.json --qa-ok
Exit 0 = pass, 1 = fail, 2 = malformed input.
"""
from __future__ import annotations

import argparse
import json
import sys


def med(doc, key):
    s = (doc or {}).get("summary") or {}
    v = s.get(key)
    return None if not isinstance(v, dict) else v.get("median")


def load(path):
    with open(path) as f:
        return json.load(f)


def fmt(v, nd=4):
    return "n/a" if v is None else f"{v:.{nd}f}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--baseline2", required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--candidate2", default=None)
    ap.add_argument("--min-delta", type=float, default=0.005,
                    help="required relative improvement (default 0.5%%)")
    ap.add_argument("--qa-ok", action="store_true",
                    help="QA probe byte-identical (else pass is withheld)")
    ap.add_argument("--skip-token-check", action="store_true",
                    help="only when the decision run used --output-len 1 or "
                         "token-identical outputs were verified externally")
    args = ap.parse_args(argv)

    try:
        b1, b2 = load(args.baseline), load(args.baseline2)
        c1 = load(args.candidate)
        c2 = load(args.candidate2) if args.candidate2 else None
    except (OSError, json.JSONDecodeError) as e:
        print(f"malformed input: {e}", file=sys.stderr)
        return 2

    keys = {"tpot": "Median TPOT (ms)",
            "tput": "Output token throughput (tok/s)",
            "tokens": "Total generated tokens"}
    v = {}
    for tag, doc in (("b1", b1), ("b2", b2), ("c1", c1), ("c2", c2)):
        if doc is None:
            continue
        for short, key in keys.items():
            v[(tag, short)] = med(doc, key)

    b1_tpot, b2_tpot = v[("b1", "tpot")], v[("b2", "tpot")]
    c1_tpot = v[("c1", "tpot")]
    b1_tput, b2_tput = v[("b1", "tput")], v[("b2", "tput")]
    c1_tput = v[("c1", "tput")]
    if None in (b1_tpot, b2_tpot, c1_tpot, b1_tput, b2_tput, c1_tput):
        print("missing Median TPOT / Output token throughput in a summary",
              file=sys.stderr)
        return 2

    band_tpot = abs(b2_tpot - b1_tpot) / b1_tpot
    band_tput = abs(b2_tput - b1_tput) / b1_tput
    delta_tpot = 1.0 - c1_tpot / b1_tpot
    delta_tput = c1_tput / b1_tput - 1.0

    tokens = [v[(t, "tokens")] for t in ("b1", "b2", "c1", "c2") if (t, "tokens") in v]
    token_match = None if any(t is None for t in tokens) else (len(set(tokens)) == 1)
    token_ok = bool(token_match) or args.skip_token_check

    c2_tpot = v.get(("c2", "tpot"))
    c2_delta = None if c2_tpot is None else abs(c2_tpot - c1_tpot) / c1_tpot

    tpot_ok = delta_tpot >= args.min_delta and delta_tpot > band_tpot
    tput_ok = delta_tput >= args.min_delta and delta_tput > band_tput
    passed = (tpot_ok or tput_ok) and token_ok and args.qa_ok

    print("metric                 B1        B2        C1        C2")
    print(f"Median TPOT (ms)   {fmt(b1_tpot)}   {fmt(b2_tpot)}   {fmt(c1_tpot)}   {fmt(c2_tpot)}")
    print(f"Output tok/s       {fmt(b1_tput)}   {fmt(b2_tput)}   {fmt(c1_tput)}   "
          f"{fmt(v.get(('c2', 'tput')))}")
    print(f"generated tokens   {v.get(('b1','tokens'))}   {v.get(('b2','tokens'))}   "
          f"{v.get(('c1','tokens'))}   {v.get(('c2','tokens'))}")
    print()
    print(f"band (A/A)      TPOT {band_tpot*100:.3f}%   tput {band_tput*100:.3f}%")
    print(f"delta (C1 vs B1) TPOT {delta_tpot*100:+.3f}%   tput {delta_tput*100:+.3f}%")
    if c2_delta is not None:
        print(f"C1 vs C2 repeatability {c2_delta*100:.3f}%")
    print(f"token_count_match {token_match}   skip_token_check {args.skip_token_check}"
          f"   qa_ok {args.qa_ok}")
    print()
    print("checks: tpot_ok", tpot_ok, " tput_ok", tput_ok,
          " token_ok", token_ok, " qa_ok", args.qa_ok)
    print("VERDICT:", "PASS" if passed else "FAIL")
    if not passed:
        if not (tpot_ok or tput_ok):
            print("  reason: delta below 0.5% or below the A/A band")
        elif not token_ok:
            print("  reason: generated-token totals differ; rerun with "
                  "--output-len 1 or verify token-identical outputs")
        elif not args.qa_ok:
            print("  reason: QA not signalled ok")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
