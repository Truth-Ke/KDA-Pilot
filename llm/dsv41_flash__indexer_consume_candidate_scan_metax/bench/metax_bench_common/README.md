# Shared MetaX benchmark components

Extracted only after **two** tasks proved they needed the same code (plan PR-3:
"只提取两个任务已证实可共用的代码"). Four tasks use these verbatim: `qwen3_8b__rmsnorm_metax`,
`qwen3_32b__rmsnorm_metax`, `qwen3_8b__linear_gemm_metax` and
`qwen3_32b__linear_gemm_metax` (all five `benchmark.py` copies are
byte-identical to the template). `qwen3_8b__fused_add_rmsnorm_metax` is the
documented exception: it forks the template to add in-place fresh-state prepare
hooks and a per-regime verdict, and carries its own summarizer.

## Files

- `../standalone_metax_benchmark_template.py` supplies the out-buffer runner.
  Fused Add-RMSNorm adds fresh input state outside each timed window.
- `metax_gate.py` checks device visibility, run-boundary idleness and task isolation.
- `summarize_results.py` compares result rows with the frozen workload and
  scores the two M-size regimes separately.

The three adapters own their operator contracts and stay with their tasks.
Task-only remote bundles carry copies of the gate and verdict helpers.

## Verdict

Run `summarize_results.py --self-test` for the offline checks. Pass `--floor`
with the task-specific A/A floor. Use `--also` with a distinct, comparable repeat
for promotion. Each benchmark invocation records a run ID, A/A or A/B mode,
task code digest, runtime package versions, and physical device identity.
The report keeps the lower observed ratio and spread per regime. A one-run
positive result is provisional. Historical JSONL without these fields can
still be scored individually.

## Remote-directory isolation

Every executor (lead, each subagent, each CLI session) must sync to its own
`/tmp/kda-metax/tasks/<tag>/<task-name>`. Sharing the plain task path caused a
real collision in which one session's sync overwrote another's in-flight
results file. Git worktree isolation alone is not enough on a shared container.
