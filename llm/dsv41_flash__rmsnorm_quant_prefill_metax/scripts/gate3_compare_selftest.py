"""CPU-only self-test of scripts/gate3_compare.py (policy 12 §7 comparator).

Builds synthetic OFF-ON-OFF arm documents and asserts the verdict logic:
PASS above max(0.5%, A/A band), FAIL below it, INCONCLUSIVE on missing
post-timing activation proof / incomplete evidence, and the output_len=1
fallback when token trajectories differ.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
COMPARE = os.path.join(HERE, "gate3_compare.py")
PY = sys.executable


def response(p, r):
    return {"prompt_sha": p, "response_sha": r, "success": True, "error": None,
            "finish_reason": "length", "ttft_s": 0.01, "tpot_s": 0.01,
            "output_tokens": 8, "meta_info": {"spec_accept_length": 2.0},
            "cache": {}}


def doc(tps, sha_prefix="same"):
    norm = {k: None for k in (
        "framework_version", "candidate_id", "model", "status",
        "measurement_kind", "hardware", "workload", "sla", "metrics",
        "spec_decode", "cache", "server_command", "benchmark_command",
        "artifacts")}
    norm["status"] = "ok"
    norm["metrics"] = {"output_token_throughput": tps}
    rounds = []
    for i in range(3):
        rounds.append({
            "round": i,
            "metrics": {"ttft_p50_s": 0.01, "tpot_p50_s": 1.0 / tps},
            "spec_accept_length_real": 2.0,
            "responses": [response("p0", f"{sha_prefix}0"),
                          response("p1", f"{sha_prefix}1")],
        })
    return {"rounds": rounds, "median_output_tps": tps, "normalized": norm}


def write(dirpath, label, value):
    with open(os.path.join(dirpath, label + ".json"), "w") as f:
        json.dump(value, f)


def act(dirpath, name, ok=True):
    with open(os.path.join(dirpath, f"activation_{name}_post.txt"), "w") as f:
        f.write(f"ACTIVATION_{name}_post={'PASS' if ok else 'FAIL'}\n")


def run(dirpath):
    out = os.path.join(dirpath, "summary.json")
    r = subprocess.run([PY, COMPARE, "--dir", dirpath, "--out", out],
                       capture_output=True, text=True, timeout=60)
    with open(out) as f:
        return json.load(f), r.returncode


def scenario(name, fn):
    d = tempfile.mkdtemp(prefix="g3cmp_")
    try:
        fn(d)
        summary, rc = run(d)
        return name, summary, rc
    finally:
        for f in os.listdir(d):
            os.unlink(os.path.join(d, f))
        os.rmdir(d)


def base(d, c1_tps=101.5, b0b_tps=100.2, mutate=None,
         b0_sha="same", c1_sha="same", len1=True):
    b0 = doc(100.0, b0_sha)
    c1 = doc(c1_tps, c1_sha)
    b0b = doc(b0b_tps, b0_sha)
    if mutate:
        mutate(c1)
    write(d, "B0", b0)
    write(d, "C1", c1)
    write(d, "B0b", b0b)
    if len1:
        write(d, "B0_len1", doc(50.0, "L"))
        write(d, "C1_len1", doc(50.75, "L"))
    act(d, "baseline")
    act(d, "candidate")


def main():
    results = []

    def s_pass(d):
        base(d)

    def s_fail(d):
        base(d, c1_tps=100.3)

    def s_incon(d):
        base(d)
        act(d, "candidate", ok=False)

    def s_len1(d):
        base(d, b0_sha="aa", c1_sha="bb", len1=True)

    def s_evidence(d):
        base(d)
        p = os.path.join(d, "C1.json")
        x = json.load(open(p))
        del x["normalized"]["sla"]
        json.dump(x, open(p, "w"))

    cases = [
        ("PASS", s_pass, "PASS"),
        ("FAIL_below_floor", s_fail, "FAIL"),
        ("INCONCLUSIVE_no_activation", s_incon, "INCONCLUSIVE"),
        ("LEN1_fallback", s_len1, "PASS"),
        ("INCONCLUSIVE_incomplete_evidence", s_evidence, "INCONCLUSIVE"),
    ]
    ok = True
    for name, fn, want in cases:
        _, summary, rc = scenario(name, fn)
        got = summary["verdict"]
        good = got == want and (rc == 0) == (want == "PASS")
        if name == "LEN1_fallback":
            good = good and summary["used_output_len1"] is True
        if name == "INCONCLUSIVE_no_activation":
            good = good and summary["activation"]["candidate_post"][0] is False
        if name == "INCONCLUSIVE_incomplete_evidence":
            good = good and bool(summary["evidence_problems"])
        print(f"{name}: verdict={got} rc={rc} "
              f"aa={summary['aa_band_tps']:.4f} gain={summary['gain_tps']:.4f} "
              f"-> {'ok' if good else 'MISMATCH'}")
        ok = ok and good
    print("COMPARE_SELFTEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
