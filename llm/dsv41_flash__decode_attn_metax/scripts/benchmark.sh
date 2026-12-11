#!/bin/bash
# Benchmark stage: in-process ABBA duel vs the deployed baseline; hash-chained.
set -euo pipefail
RUN_ID=${1:?usage: benchmark.sh <run_id>}
source scripts/kda_guard.sh
require_kda_stage benchmark "$RUN_ID" benchmark_log
B="runs/$RUN_ID/build"
[ -f "runs/$RUN_ID/correctness.json" ] || { echo "missing correctness" >&2; exit 5; }
[ -f "$B/binary.sha256" ] || { echo "missing build evidence" >&2; exit 5; }
mkdir -p "runs/$RUN_ID/benchmark_log"

python3 eval/benchmark.py --candidate src/candidate.py --run-id "$RUN_ID" \
  --out "runs/$RUN_ID/benchmark.json"

python3 - "$RUN_ID" <<'PY'
import hashlib
import json
import sys

WINDOW_FLOOR_MS = 2.0
AA_THRESHOLD_PCT = 3.0
OBSERVED_MIN = 1.03
WEIGHTED_MIN = 1.15

run_id = sys.argv[1]
b = f"runs/{run_id}/build"
src = open(f"{b}/source.sha256").read().splitlines()
source_sha = hashlib.sha256(("\n".join(src) + "\n").encode()).hexdigest()
binary_sha = open(f"{b}/binary.sha256").read().strip()
corr = json.load(open(f"runs/{run_id}/correctness.json"))
assert corr["source_sha256"] == source_sha, "source hash chain mismatch"
assert corr["binary_sha256"] == binary_sha, "binary hash chain mismatch"
doc = json.load(open(f"runs/{run_id}/benchmark.json"))
doc["candidate_id"] = open(f"runs/{run_id}/candidate.txt").read().split()[0]
doc["source_sha256"] = source_sha
doc["binary_sha256"] = binary_sha
doc["correctness_run"] = run_id
doc["correctness_binary_sha256"] = binary_sha
for w in doc["workloads"]:
    w["speedup"] = w["baseline_median_ms"] / w["median_ms"]
    assert min(w["window_ms"]) >= WINDOW_FLOOR_MS, \
        f"{w['name']}: candidate window below floor"
    assert min(w["baseline_window_ms"]) >= WINDOW_FLOOR_MS, \
        f"{w['name']}: baseline window below floor"
    assert w["burst"] >= max(w["burst_candidate_min"], w["burst_baseline_min"]), \
        f"{w['name']}: burst below calibrated minimum"
    assert w["aa_measured_pct"] <= AA_THRESHOLD_PCT, \
        f"{w['name']}: measured A/A above declared gate"
    assert w["clock_before_mhz"] is not None and w["clock_after_mhz"] is not None, \
        f"{w['name']}: missing XCORE clock sample"
json.dump(doc, open(f"runs/{run_id}/benchmark.json", "w"), indent=2)
print("weighted", doc["weighted_speedup"])
for w in doc["workloads"]:
    print(f"  {w['name']:>14} {w['speedup']:.3f}x AA={w['aa_measured_pct']:.2f}% "
          f"valid={w['valid']} ok={w['ok']}")
ok = doc["weighted_speedup"] >= WEIGHTED_MIN and all(
    (w["speedup"] >= OBSERVED_MIN if w["weight"] > 0
     else w["speedup"] >= 1.0 - w["aa_measured_pct"] / 100.0) and w["valid"]
    for w in doc["workloads"])
print("BENCHMARK", "OK" if ok else "BELOW TARGET")
sys.exit(0 if ok else 7)
PY
