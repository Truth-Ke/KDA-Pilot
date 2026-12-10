# MetaX C500 LLM tasks

The capture files under each task's `docs/` directory record real SGLang
call signatures. Counts are for call coverage. Profiling establishes GPU
time and the expected payoff of an optimization.

| Task | Production calls | Warmup-only calls | Workloads (production / total) | Review status |
| --- | ---: | ---: | ---: | --- |
| [Qwen3-8B Fused Add-RMSNorm](qwen3_8b__fused_add_rmsnorm_metax/docs/decision.md) | 7,272 | 32,760 | 13 / 22 | Provisional, comparable repeat due |
| [Qwen3-8B RMSNorm](qwen3_8b__rmsnorm_metax/docs/decision.md) | 101 | 455 | 13 / 22 | Pending task-local evidence |
| [Qwen3-8B Linear](qwen3_8b__linear_gemm_metax/docs/decision.md) | 14,544 | 65,520 | 52 / 88 | Historical NO-GO, current build unverified |
| [Qwen3-32B RMSNorm](qwen3_32b__rmsnorm_metax/docs/captured_kernel_api_shapes.json) | 198 | 226 | 12 / 17 | Capture available |
| [Qwen3-32B Linear](qwen3_32b__linear_gemm_metax/docs/captured_kernel_api_shapes.json) | 50,688 | 57,856 | 48 / 68 | Capture available |

For task-local results, report M ≤ 8 and M > 8 separately. These are shape
proxies for decode and prefill. The capture's request labels describe traffic
scenarios. The task-local [MetaX rules](docs/metax_kernel_optimization_rules.md)
define the workload, numerical and timing contracts.
