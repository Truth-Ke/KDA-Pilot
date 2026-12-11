#!/usr/bin/env python3
"""Gate 1: Amdahl E2E upper bound for the DSV4.1 indexer decode chain (C550).

Inputs:
  - runs/<id>/gate0/gate0_chain.json   (from scripts/analyze_trace.py, augmented
    with the in-scope chain set), or an explicit --chain-us
  - a real steady TPOT denominator (--tpot-ms), never a kernel-time sum.

Rule (report section 11.1 / 11.2 worked examples):
    f     = in-scope chain device time per decode step / measured TPOT
    Delta = f * (1 - 1/S)   [fraction of E2E time saved at chain speedup S]
    Delta < 1.0%   ->  REJECT before coding.

The report prints `Delta = 1 - 1/((1-f)+f/S)`; that expression equals
`1 - S_e2e` and is negative for every S>1, while every worked example in
section 11.2/11.3 uses the equivalent time-saved form implemented here
(e.g. f=9.5%, S=1.34 -> 2.4%). The correction is recorded in docs/gate1.md;
it is not a change of the 1.0% threshold.

The in-scope set is the chain the candidate can actually replace:
mask + maxima + publish_keep + topk_transform + block-selection torch topk +
the int8-logits-adjacent cast/gather overhead that only exists for this path.
`int8_paged_mqa_logits` itself is DeepGEMM/mcoplib (out of scope: propose,
do not build) and is reported separately, never used to argue for a fusion.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys

# roles counted as addressable by the planned fusion, split into two scopes
# (kept in one dict so the JSON records what was and was not counted)
SCOPE_BY_ROLE = {
    # full planned fusion: mask + block selection + top-k replacement
    "full": {"mask", "maxima", "publish_keep", "topk_transform_v1",
             "block_topk_torch"},
    # mask-elision-only candidate
    "mask": {"mask"},
}


def delta(f: float, s: float) -> float:
    return f * (1.0 - 1.0 / s)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate0", default=None,
                    help="gate0_chain.json with per-stage role rollups")
    ap.add_argument("--chain-us", type=float, default=None,
                    help="override: in-scope chain us per decode step")
    ap.add_argument("--stage", default="DECODE")
    ap.add_argument("--scope", choices=sorted(SCOPE_BY_ROLE), default="full")
    ap.add_argument("--tpot-ms", type=float, required=True)
    ap.add_argument("--s", type=float, default=1.5,
                    help="assumed chain speedup for the pass rule")
    ap.add_argument("--s-scan", default="1.25,1.5,2.0,3.0,1000000")
    ap.add_argument("--min-pct", type=float, default=1.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    chain_us = args.chain_us
    roles = {}
    source = "explicit --chain-us"
    if chain_us is None:
        if not args.gate0:
            print("ERROR: need --gate0 or --chain-us", file=sys.stderr)
            return 3
        g0 = json.load(open(args.gate0))
        st = g0["stages"].get(args.stage)
        if st is None:
            print(f"ERROR: stage {args.stage} not in {args.gate0}", file=sys.stderr)
            return 3
        roles = {r["role"]: r for r in st.get("chain", [])}
        wanted = SCOPE_BY_ROLE[args.scope]
        chain_us = sum(r.get("us_per_bin") or 0.0 for r in roles.values()
                       if r["role"] in wanted)
        source = f"{args.gate0} stage={args.stage} scope={args.scope}"

    tpot_us = args.tpot_ms * 1000.0
    f = chain_us / tpot_us
    scan = {}
    for tok in args.s_scan.split(","):
        s = float(tok)
        scan[tok] = {
            "speedup": s,
            "delta_pct": 100.0 * delta(f, s),
            "pass_1pct": delta(f, s) >= args.min_pct / 100.0,
        }
    d_s = delta(f, args.s)
    verdict = "PASS" if d_s >= args.min_pct / 100.0 else "REJECT"

    doc = {
        "verdict": verdict,
        "rule": "Delta = f*(1-1/S) >= 1.0%; f = chain_us_per_decode_step / TPOT",
        "tpot_ms": args.tpot_ms,
        "in_scope_chain_us_per_step": chain_us,
        "f_pct": 100.0 * f,
        "assumed_speedup_s": args.s,
        "delta_pct_at_s": 100.0 * d_s,
        "sensitivity": scan,
        "source": source,
        "scope_roles": sorted(SCOPE_BY_ROLE[args.scope]),
        "roles": {k: {"calls_per_bin": v.get("calls_per_bin"),
                      "us_per_bin": v.get("us_per_bin")}
                  for k, v in roles.items()},
        "note": ("REJECT is final before coding only when even the measured "
                 "in-scope chain at the stated S is below 1.0%. A missing "
                 "measurement is BLOCKED, not REJECT."),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(doc, open(args.out, "w"), indent=2)
    print(f"GATE1 {verdict}: chain={chain_us:.1f} us/step f={100*f:.2f}% "
          f"TPOT={args.tpot_ms} ms S={args.s} delta={100*d_s:.2f}%")
    for tok, rec in scan.items():
        print(f"  S={tok:>7} delta={rec['delta_pct']:.2f}% "
              f"{'PASS' if rec['pass_1pct'] else 'REJECT'}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
