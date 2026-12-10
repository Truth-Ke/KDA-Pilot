# Shared MetaX benchmark components

Extracted only after **two** tasks proved they needed the same code (plan PR-3:
"只提取两个任务已证实可共用的代码"). Both `qwen3_8b__rmsnorm_metax` and
`qwen3_8b__linear_gemm_metax` use these verbatim.

## Files

| File | Purpose |
| --- | --- |
| `../standalone_metax_benchmark_template.py` | The shared NVIDIA template plus exactly three MetaX patches. Copy to `bench/benchmark.py`. |
| `metax_gate.py` | Program-level gates: device identity, before/after idleness, `sglang` import isolation. Copy to `bench/metax_gate.py`. |
| `summarize_results.py` | Exit-code verdict with `--self-test`. Copy to `bench/summarize_results.py`. |

## The three patches to the shared template

Everything else — timing, calibration, A/B ordering, poisoning, process
isolation, statistics — is **unchanged** from
`llm/docs/standalone_llm_benchmark_template.py`.

1. **Device tool selection.** `_smi_tool()` picks `mx-smi` when
   `torch.cuda.get_device_name()` reports MetaX, else `nvidia-smi`. Provenance
   keys become `smi_tool` / `device_smi_before` / `device_smi_after`.
2. **Gates.** `metax_gate.assert_device_identity()` and `assert_idle()` run
   before and after the whole run; `assert_no_banned_imports()` runs in each
   measurement worker; `_poison_self_test()` proves the comparator rejects a
   NaN output that was never written.
3. **Common inner-iteration count.** The shared template calibrates each side
   independently, which lets the faster side run a shorter timing window. The
   MetaX plan (§10.1) requires one common count, so both sides take
   `max(baseline_inner, candidate_inner)`.

## Task-specific code stays in the task

`adapter.py`, `correctness.py`, `baseline/`, `solution/` and `workloads.json`
are **not** shared. They encode the operator contract, which differs per task.

## Regression floor is chip-specific

`summarize_results.py` defaults to **0.96**, derived from a measured C500 A/A
run (wall geomean 1.0045, min 0.965, max 1.038). Identical code on both sides
read as low as 0.965 on this chip, so B200's 0.97 floor would reject pure
measurement noise. **Re-derive this on a different chip or container image**
before reusing it — it is a measurement, not a constant.

## Remote-directory isolation

Every executor (lead, each subagent, each CLI session) must sync to its own
`/tmp/kda-metax/tasks/<tag>/<task-name>`. Sharing the plain task path caused a
real collision in which one session's sync overwrote another's in-flight
results file. Git worktree isolation alone is not enough on a shared container.