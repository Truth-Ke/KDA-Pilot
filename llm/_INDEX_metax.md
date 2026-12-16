# MetaX LLM tasks

Two validated MetaX C500 task records are retained. Read each prompt with its
adjacent `config.toml`; task-local decisions and evidence stay in the task
directory.

| Task | Result | Entry point |
| --- | --- | --- |
| Qwen3-8B Fused Add-RMSNorm | **GO** (RLCR-reviewed): small M 1.2151x / large M 1.5976x, floor 0.99; independent replication 1.2100x / 1.5989x | [prompt](qwen3_8b__fused_add_rmsnorm_metax/prompt.md) · [results](qwen3_8b__fused_add_rmsnorm_metax/docs/results.md) |
| Qwen3-8B RMSNorm | **PROMOTE**: small M 1.0834x / large M 1.2869x (lower of 3 runs, A/A 1.0011/1.0010); all nine gates pass incl. formal repeat | [prompt](qwen3_8b__rmsnorm_metax/prompt.md) · [results](qwen3_8b__rmsnorm_metax/docs/results.md) |

Use the [LLM guide](README.md) for launch and capture. Check the task's local
runner before using the [shared scorer](docs/metax_bench_common/README.md).
The [MetaX rules](docs/metax_kernel_optimization_rules.md) define the workload,
numerical and timing contracts.
