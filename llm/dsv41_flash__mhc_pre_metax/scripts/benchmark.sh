#!/bin/bash
# Benchmark stage: in-process ABBA duel vs the baseline; hash-chained.
set -euo pipefail
RUN_ID=${1:?usage: benchmark.sh <run_id>}
source scripts/kda_guard.sh
require_kda_stage benchmark "$RUN_ID" benchmark_log
B="runs/$RUN_ID/build"
[ -f "runs/$RUN_ID/correctness.json" ] || { echo "missing correctness" >&2; exit 5; }
[ -f "$B/binary.sha256" ] || { echo "missing build evidence" >&2; exit 5; }
mkdir -p "runs/$RUN_ID/benchmark_log"

python3 eval/benchmark.py --candidate src/candidate.py --run-id "$RUN_ID" \
  --baseline-module eval/baseline_deployed.py \
  --out "runs/$RUN_ID/benchmark.json"

python3 - "$RUN_ID" <<'PY'
import hashlib
import json
import sys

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
    assert min(w["window_ms"]) >= 2.0 and min(w["baseline_window_ms"]) >= 2.0
    assert w["burst"] >= max(w["burst_candidate_min"], w["burst_baseline_min"])
json.dump(doc, open(f"runs/{run_id}/benchmark.json", "w"), indent=2)
print("weighted", doc["weighted_speedup"])
for w in doc["workloads"]:
    print(f"  {w['name']:>14} {w['speedup']:.3f}x AA={w['aa_measured_pct']:.2f}% "
          f"valid={w['valid']}")
# This task's binding acceptance is operator-level (roofline util >=70% and
# >=5% vs the deployed kernel(s), docs/plan.md), not the legacy weighted
# e2e target.  The ABBA stage enforces only "no observed-shape regression":
# every observed workload >=1.03x and every guard inside the A/A noise band.
# The weighted value is recorded but is not a pass condition here.
ok = all(
    (w["speedup"] >= 1.03 if w["weight"] > 0
     else w["speedup"] >= 1.0 - w["aa_measured_pct"] / 100.0) and w["valid"]
    for w in doc["workloads"])
print("BENCHMARK", "OK" if ok else "BELOW TARGET")
sys.exit(0 if ok else 7)
PY
