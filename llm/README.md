# KDA-Pilot LLM Kernel Interface Tasks

For MetaX C500/C550, start with the deployed SGLang call and its measured
workload. A CPU audit (`[task] family = "audit"`) ends with its findings and
handoff. An operator task may first need a CPU feasibility decision. Preserve
the source prompt's objectives, priorities and conditional alternatives through
gen-plan and review; reconcile conflicts explicitly.

1. Set `[task]` fields `platform = "metax"` and `arch = "c500"` or `"c550"`.
   In prompt.md, give the interface, deployment, acceptance metric and scope.
2. For a measured operator use `scripts/build_metax_workloads.py` with records
   and request markers. Re-run with `--check` to verify the frozen workload.
   Request scenario counts stay in the capture document.
3. From the repository root, run `llm/scripts/launch_kda_kernel_task.sh llm/<task>`
   on a ref containing the task. Set `KDA_NO_CLAUDE=1` to inspect the draft.
   Follow [MetaX rules](docs/metax_kernel_optimization_rules.md) and the
   [benchmark guide](docs/metax_bench_common/README.md). Independent Codex
   review in MetaX tasks follows [AGENTS.md](AGENTS.md).

Each generated kernel task owns:

```text
prompt.md       task card for the agent
config.toml     task/build/benchmark defaults
baseline/       deployed source when available, otherwise document the binary API
solution/       optimized candidate source
bench/          standalone benchmark and correctness harness
docs/           evidence.json and source notes
profile/        optional profiling notes for later optimization loops
tests/          task-local correctness tests
```

## From task card to decision

Use the [task index](_INDEX_metax.md) to find a starting point. The launcher
reads the target and task family from the selected Git ref. Commit the task
card and configuration before launching. Each run gets its own worktree and
review base. A preview with `KDA_NO_CLAUDE=1` still creates both.

| Task | What to deliver |
| --- | --- |
| CPU audit | Source differences, ownership, likely payoff, and handoff |
| Feasibility check | Verify the required API or trace. If blocked, record the missing evidence and resume condition. |
| Kernel optimization | Compare a candidate to the deployed MetaX source or binary API. Record correctness, measured paths, cost and decision. |

For a kernel task, use the [design skill](skills/metax-kernel-design/SKILL.md)
to choose a small experiment. The [profiling skill](../external/metax-profile-skill/SKILL.md)
helps attribute time. The [benchmark guide](docs/metax_bench_common/README.md)
covers full runs, A/A calibration, repeats and exit codes.

## Freeze a capture

Run from the repository root. Set `TASK` to the directory name under `llm/`,
`SYMBOL` to the exact captured function, `MODEL` to the deployed model and
`CAPTURE` to the capture directory. The first command writes the workload
and its provenance. Use it for a new task before tuning.

```bash
capture_args=(
  --repo-root . --task "$TASK" --function "$SYMBOL" --model "$MODEL"
  --records "$CAPTURE/all-calls.jsonl" --markers "$CAPTURE/markers.jsonl"
)
python3 llm/scripts/build_metax_workloads.py "${capture_args[@]}"
python3 llm/scripts/build_metax_workloads.py "${capture_args[@]}" --check
```

For operator-specific groups, use the initial row IDs to make a JSON object
mapping every production ID to one group name. Pass `--regime-map "$GROUPS_FILE"`
to both commands when freezing that definition. Keep the mapping with the
task. Choose a grouping that changes a correctness or performance decision.

The capture document records `request_scenario_calls` for each row. The
`scenario` on a deduplicated row is the most frequent matching request label.
A phase or dispatch claim needs evidence from the actual call. Warmup-only
rows participate in correctness and stay outside performance scoring.

## Target and evidence

Check the [MetaX rules](docs/metax_kernel_optimization_rules.md) before
selecting a candidate. Evaluate MCTlass first for every operator. Complex
production kernels require MCTlassEx or MCTlass Base. Reserve mcTriton for
simple operators or prototypes. See §7 for a worked Wiki search after a miss.

Check the harness on a small case before formal measurements. If performance
matters, diagnose losses and test promising changes after correctness passes.
Report the measured limit, missing dependency or remaining work when stopping
short of the target. Keep off-target measurements labeled as diagnostic.

<details>
<summary>Original NVIDIA capture workflow</summary>


`scripts/` holds the two capture stages and the task generator:

1. **Cookbook-aligned profile** — one torch-profiler trace per scenario, then
   `scripts/extract_kernel_shapes.py --trace <TP-0.trace.json.gz> --label
   <scenario> --out-dir <dir>` per label to get the per-kernel GPU-time shares
   with CPU-op provenance. Two practical notes: a CPU+GPU trace records
   continuously from arm until `num_steps` is reached, so arm it only once the
   workload is already in steady state (an idle gap makes the export large
   enough to trip the request watchdog), and a CUDA-graph replay has no
   per-kernel CPU launcher, so provenance needs one short `--disable-cuda-graph`
   window. `--provenance-from` merges that window's kernel -> interface mapping
   into per-scenario shares taken from small GPU-only traces.
2. **Kernel API shapes** — launch with `scripts/sglang_capture_shape_sitecustomize.py`
   on `PYTHONPATH` plus `KDA_CAPTURE_SHAPES_JSONL`, walk the scenarios with the
   model's `run_<model>_shape_capture_requests.py`, then
   `scripts/aggregate_sglang_shape_capture.py --records ... --markers ...
   --only <task slugs>` to write `docs/captured_kernel_api_shapes.json` and
   `bench/workloads.json`. Pass `--only`: a capture run covers one model, and
   without it every other model's task matches nothing.
3. **Task generation** — `scripts/build_e2e_tasks.py --shapes-dir ... --model ...
   --model-slug ... --threshold 3.0`. `--interface-map` supplies vendor
   exclusions and interface names for kernels whose launcher registers no torch
   op (JIT tvm-ffi modules); see `scripts/kimi_k3_kernel_interface_map.json`.
   `--provenance-note` records a capture host that differs from the
   optimization target.

Raw per-scenario shares land in `scripts/data/<model_slug>/` so a task's
selection can be re-derived without re-running the model.

The important rule is symmetry: copy the relevant upstream SGLang implementation
into `baseline/`, expose baseline and candidate through matching local
interfaces, and benchmark only task-local code on one idle target GPU. The live
SGLang server is used for shape discovery and target selection, not as the
correctness or benchmark baseline. Do not require `sglang serve`, `run_capture`,
TP/EP, or an all-GPU idle serving slot during the kernel optimization loop.

</details>
