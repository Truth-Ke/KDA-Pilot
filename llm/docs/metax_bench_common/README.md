# Shared MetaX benchmark components

Copy the template as `bench/benchmark.py` and both Python helpers into
`bench/`. Existing tasks may carry versioned copies. Keep task-specific
fresh-state hooks for in-place operators.

## Files

- `../standalone_metax_benchmark_template.py` supports preallocated outputs and symmetric allocation-return calls.
  For mutable inputs, implement both hooks `prepare_baseline(workload, inputs, n)`
  and `prepare_candidate(workload, inputs, n)`. Prepare independent slots with
  matching values from the trial seed. Each call consumes one fresh slot.
  Slot zero exposes the correctness outputs. Verify mutations and a skipped
  launch with the task oracle. Leave work required by the operator timed.
- `metax_gate.py` checks device visibility, run-boundary idleness and task isolation.
- `summarize_results.py` compares result rows with the frozen workload and
  scores production groups separately. Set `regime` in the frozen rows for
  task-defined groups. For captures, pass `--regime-map groups.json` to
  `build_metax_workloads.py` on freeze and on `--check`. The file maps each
  production row ID to its group. Older tensor captures use M-size proxies, other
  ungrouped records use a single group. The proxy names are legacy keys.

The adapters own operator-specific correctness and route reporting.
Task-only remote bundles carry copies of the gate and verdict helpers.

## Run the shared harness

Start in a task directory containing the copied runner, both helpers,
`adapter.py` and frozen `workloads.json`. On the selected MACA host, set
`KDA_GPU_ID` to the idle physical card assigned to the task. In a full
checkout the following commands prepare the current shell. For a task-only
bundle, use the synced path to `platforms/metax.py` and include the task's
`config.toml` so the runner can compare its target with the observed GPU.

```bash
repo=$(git rev-parse --show-toplevel)
export REMOTE_GPU_ID="${KDA_GPU_ID:?set the physical id first}"
python3 "$repo/platforms/metax.py" --device "$REMOTE_GPU_ID" --json
eval "$(python3 "$repo/platforms/metax.py" --device "$REMOTE_GPU_ID" --env)"
python3 bench/summarize_results.py --self-test
```

The runner uses logical `cuda:0`. For a quick experiment, set `ROW_ID` to a
frozen ID and save the result separately.

```bash
python3 bench/benchmark.py --only "$ROW_ID" --out runs/screen.jsonl
```

For the final comparison use a fresh output directory and a fixed code
revision. Set `FLOOR` to the task's agreed minimum row ratio derived from
calibration. Run the scorer after the full A/A and both A/B runs complete.

```bash
mkdir -p runs
run_dir=$(mktemp -d runs/formal.XXXXXX)
KDA_AA=1 python3 bench/benchmark.py --out "$run_dir/aa.jsonl"
KDA_AA=0 python3 bench/benchmark.py --out "$run_dir/ab1.jsonl"
KDA_AA=0 python3 bench/benchmark.py --out "$run_dir/ab2.jsonl"
python3 bench/summarize_results.py \
  --results "$run_dir/ab1.jsonl" --also "$run_dir/ab2.jsonl" \
  --aa "$run_dir/aa.jsonl" --floor "${FLOOR:?set the task floor}" \
  --objective auto --json "$run_dir/verdict.json"
```

Keep the result paths in the run log and retain the evidence before the
remote directory is cleaned. A/A calls the baseline twice. The scorer compares
device, code, runtime and sampling settings across runs. Use separate run IDs
for independent repeats. The A/A reference must match the workload and
measurement conditions.

## Interpret the verdict

| Exit | Verdict | Meaning |
| --- | --- | --- |
| 0 | PROMOTE | The shared standalone gates passed across comparable repeats. Check the task-specific target separately. |
| 1 | NO-GO | Inspect the failed gates. A missing row or mismatched repeat calls for a measurement fix. |
| 2 | PROVISIONAL | One A/B run passed. An independent repeat is required. |
| 2 | CALIBRATION | A single complete A/A run was scored. |

These codes describe completed verdicts. Argument errors can also exit 2.
Read the verdict field in the JSON report. The benchmark runner's own exit
code only checks whether the selected cases passed.

### Development feedback and eligibility

Read `performance_feedback` alongside `eligibility`. For example, a C500
diagnostic run can pass the performance gates while `non_deploy_evidence`
keeps it ineligible for a C550 decision.

- `passed` and `missed` refer to the shared performance gates. Inspect
  `reasons` for a missed row floor, group comparison or traffic objective.
- `invalid` covers incomplete or incomparable measurements and a traffic
  objective with missing call counts. A/A calibration is `not_applicable`.
- `most_costly_regression` and `largest_savings` identify the first run's
  production rows by wall time saved. Complete call counts weight these
  differences. With partial counts, compare per-call costs. Each entry in
  `retests` reports its own extremes.
- `eligibility` lists constraints on using the evidence, including device
  mismatch and missing repeats. Check the final verdict for promotion.

Use `candidate_route(workload, inputs)` to report the selected path outside
timing. Return `fallback` for the deployed implementation. Declare groups
intentionally left on that path with `--parity`. They still have to meet the
row floor and count toward traffic. At least one group must improve.

Choose the objective before tuning. With positive observed counts for every
production row, `--objective auto` adds a traffic check to the group gates.
Each repeat must save time over the mix, including fallback calls. The estimate
sums count × median wall time per arm and excludes warmup and regression rows.
It estimates serial call cost, without modeling overlapping work. For incomplete
counts, auto uses group checks alone. Use `--objective traffic` to require
counts or `--objective groups` for independent groups whose frequencies cannot
be pooled. Task-specific tail or throughput goals need their own scorer.

## Remote-directory isolation

Give each executor its own remote directory, for example
`/tmp/kda-metax/tasks/<tag>/<task-name>`. Sharing the plain task path caused a
real collision in which one session's sync overwrote another's in-flight
results file. Git worktree isolation alone is not enough on a shared container.
