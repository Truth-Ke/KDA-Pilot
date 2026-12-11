"""Gate 3 result comparator (policy 12 §2 + §7 evidence contract, CPU-only).

OFF-ON-OFF design: B0 (candidate OFF) -> C1 (ON) -> B0b (OFF again). The A/A
band is |B0b - B0| / B0; the pass rule is
    C1 >= B0 * (1 + max(0.5%, A/A band))
(or the equivalent p50 TPOT reduction), with:

  * token-identical trajectories between B0 and C1; if they differ, fall back
    to output_len=1 runs (B0_len1/C1_len1) or INCONCLUSIVE;
  * evidence completeness: normalized rows present and per-request records
    kept (failures/truncations included);
  * post-timing dispatch proof: activation_baseline_post.txt and
    activation_candidate_post.txt (from gate3_activation_check.sh) must PASS;
    missing evidence => INCONCLUSIVE, never PASS.

Usage:
  python scripts/gate3_compare.py --dir runs/gate3 [--out runs/gate3/summary.json]
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys

ARMS = ("B0", "C1", "B0b")
OPTIONAL = ("A1", "N1")
MIN_GAIN = 0.005


def load(d, label):
    p = os.path.join(d, label + ".json")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def pairs(doc):
    out = set()
    for r in doc.get("rounds", []):
        for o in r.get("responses", []):
            if o.get("success"):
                out.add((o["prompt_sha"], o["response_sha"]))
    return out


def metric(doc, key):
    vals = [r.get("metrics", {}).get(key) for r in doc.get("rounds", [])]
    vals = [v for v in vals if v is not None]
    return statistics.median(vals) if vals else None


def tps(doc):
    return doc.get("median_output_tps", 0.0)


def evidence(doc, name):
    problems = []
    norm = doc.get("normalized")
    if not isinstance(norm, dict):
        problems.append(f"{name}: missing normalized row")
    else:
        for k in ("framework_version", "candidate_id", "model", "status",
                  "measurement_kind", "hardware", "workload", "sla",
                  "metrics", "server_command", "benchmark_command",
                  "artifacts"):
            if k not in norm:
                problems.append(f"{name}: normalized missing {k}")
    reqs = [o for r in doc.get("rounds", []) for o in r.get("responses", [])]
    if not reqs:
        problems.append(f"{name}: no per-request records")
    elif not all(("success" in o and "error" in o and "finish_reason" in o)
                 for o in reqs):
        problems.append(f"{name}: per-request records lack success/error/finish_reason")
    return problems


def activation_ok(d, name):
    p = os.path.join(d, f"activation_{name}_post.txt")
    if not os.path.exists(p):
        return False, f"missing activation_{name}_post.txt"
    txt = open(p, errors="ignore").read()
    ok = f"ACTIVATION_{name}_post=PASS" in txt
    return ok, ("PASS" if ok else "no PASS line")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="runs/gate3")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    docs = {k: load(args.dir, k) for k in ARMS + OPTIONAL}
    len1 = {k: load(args.dir, k + "_len1") for k in ("B0", "C1")}
    if docs["B0"] is None or docs["C1"] is None or docs["B0b"] is None:
        print("need B0.json, C1.json and B0b.json (OFF-ON-OFF) in", args.dir,
              flush=True)
        return 2

    b0, c1, b0b = docs["B0"], docs["C1"], docs["B0b"]
    aa = abs(tps(b0b) - tps(b0)) / tps(b0) if tps(b0) else 0.0
    aa_tpot = None
    t0, t1 = metric(b0, "tpot_p50_s"), metric(b0b, "tpot_p50_s")
    if t0 and t1:
        aa_tpot = abs(t1 - t0) / t0
    need = max(MIN_GAIN, aa)

    problems = evidence(b0, "B0") + evidence(c1, "C1") + evidence(b0b, "B0b")
    act_b, why_b = activation_ok(args.dir, "baseline")
    act_c, why_c = activation_ok(args.dir, "candidate")

    pb0, pc1 = pairs(b0), pairs(c1)
    same_prompts = {o["prompt_sha"] for r in b0["rounds"]
                    for o in r["responses"]} == \
                   {o["prompt_sha"] for r in c1["rounds"]
                    for o in r["responses"]}
    ident = len(pb0 & pc1) / len(pb0) if pb0 else 0.0
    token_identical = same_prompts and ident == 1.0 and bool(pb0)

    used_len1 = False
    basis_b0, basis_c1 = b0, c1
    if not token_identical:
        if len1["B0"] is not None and len1["C1"] is not None:
            used_len1 = True
            basis_b0, basis_c1 = len1["B0"], len1["C1"]
            token_identical = pairs(basis_b0) == pairs(basis_c1) and bool(pairs(basis_b0))

    gain_tps = (tps(basis_c1) - tps(basis_b0)) / tps(basis_b0) if tps(basis_b0) else 0.0
    tb0, tc1 = metric(basis_b0, "tpot_p50_s"), metric(basis_c1, "tpot_p50_s")
    gain_tpot = (tb0 - tc1) / tb0 if tb0 and tc1 else None

    complete = (not problems) and act_b and act_c and token_identical
    if not complete:
        verdict = "INCONCLUSIVE"
    elif gain_tps >= need or (gain_tpot is not None and gain_tpot >= need):
        verdict = "PASS"
    else:
        verdict = "FAIL"

    out = {
        "arms": {k: docs[k] is not None for k in ARMS + OPTIONAL},
        "aa_band_tps": aa, "aa_band_tpot": aa_tpot, "required_gain": need,
        "same_prompt_set": same_prompts, "token_identical": token_identical,
        "token_identical_frac": ident, "used_output_len1": used_len1,
        "activation": {"baseline_post": [act_b, why_b],
                       "candidate_post": [act_c, why_c]},
        "evidence_problems": problems,
        "baseline_tps": tps(basis_b0), "candidate_tps": tps(basis_c1),
        "baseline_tpot_p50_s": tb0, "candidate_tpot_p50_s": tc1,
        "gain_tps": gain_tps, "gain_tpot_p50": gain_tpot,
        "verdict": verdict,
        "rule": "OFF-ON-OFF; A/A band; >=0.5% above band; token-identical or "
                "len1; normalized rows + per-request records + post-timing "
                "dispatch proof required",
    }
    print(json.dumps(out, indent=2))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(out, f, indent=2)
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
