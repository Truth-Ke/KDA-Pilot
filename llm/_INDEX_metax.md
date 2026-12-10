# metax — standalone kernel task selection (MetaX C500)

- Model: `/mnt2/models/Qwen3-8B` (BF16, tp=1)
- Platform: MetaX MACA, chip C500 (`arch = "c500"`, `platform = "metax"`); rules
  [`docs/metax_kernel_optimization_rules.md`](docs/metax_kernel_optimization_rules.md)
- Capture (provenance only): MetaX C500, 2026-12-10, Qwen3-8B BF16 TP=1,
  `--disable-cuda-graph` (eager), radix cache ON for the shape phase, physical
  GPU 2. Labelled scenarios `prefill_sweep` / `decode_bs1` /
  `mixed_concurrency8`, with cache-busting unique prompt prefixes. Accuracy
  provenance 5/5 few-shot probes. **Timing from this run is NOT representative
  and is not used.**
- Task mode: standalone single-GPU kernel optimization; no live serve,
  run_capture, or multi-GPU e2e gate during RLCR.

## Selection evidence: captured call counts, not %-of-GPU

The NVIDIA `_INDEX_*.md` files rank tasks by max serving-profile GPU-time share
from `extract_kernel_shapes.py`. **There is no such profiler share for these
tasks.** They were selected from a MetaX serving capture of the deployed kernel
API, which records call counts and argument shapes but no per-kernel GPU-time
attribution. The table below therefore reports **captured production calls**
instead of a `% GPU` column. No percentage is implied, and none should be
inferred from these counts: call count is not time, and a high-call-count
operator can be a small share of latency.

Counts are from `docs/captured_kernel_api_shapes.json` in each task
(`production_calls`, `warmup_only_calls`, `workload_count`,
`production_workload_count`). Warmup-only calls are excluded from the production
column and kept as regression rows.

| task | category | family | Python interface | production calls | warmup-only calls | workloads (prod/total) | peak scenario | candidate route |
|---|---|---|---|---:|---:|---|---|---|
| `qwen3_8b__linear_gemm_metax` | gemm | linear_gemm | `torch.nn.functional.linear` | 14544 | 65520 | 52/88 | decode_bs1 | mctlass |
| `qwen3_8b__rmsnorm_metax` | norm | rmsnorm | `sglang.srt.layers.layernorm.rmsnorm` | 101 | 455 | 13/22 | decode_bs1 | mctriton |

### Production calls and shapes by scenario

| task | scenario | production calls | production workloads |
|---|---|---:|---:|
| `qwen3_8b__linear_gemm_metax` | decode_bs1 | 10800 | 8 |
| `qwen3_8b__linear_gemm_metax` | mixed_concurrency8 | 2448 | 8 |
| `qwen3_8b__linear_gemm_metax` | prefill_sweep | 1296 | 36 |
| `qwen3_8b__rmsnorm_metax` | decode_bs1 | 75 | 2 |
| `qwen3_8b__rmsnorm_metax` | mixed_concurrency8 | 17 | 2 |
| `qwen3_8b__rmsnorm_metax` | prefill_sweep | 9 | 9 |

Decode dominates call count in both tasks; prefill dominates bytes moved. Both
regimes are in the frozen `bench/workloads.json` and both must be reported.

## Known inconsistency: prompt.md cites an earlier capture

The hand-authored `prompt.md` in each task quotes a different, earlier capture
window than the one frozen in `docs/captured_kernel_api_shapes.json` and
`bench/workloads.json`:

| task | prompt.md says | capture JSON says |
|---|---|---|
| `qwen3_8b__rmsnorm_metax` | 110 calls, 14 shapes, 82 decode-row calls | 101 production calls, 13 production workloads, 74 calls on the `(1, 4096)` decode row |
| `qwen3_8b__linear_gemm_metax` | 15840 calls, 56 shapes, 11808 decode calls | 14544 production calls, 52 production workloads, 10800 decode_bs1 calls |

The capture JSON and `bench/workloads.json` agree with each other and are the
frozen benchmark input; treat them as authoritative for counts and shapes. The
`prompt.md` figures have not been reconciled. Neither set is a latency claim.

## Not portable from the NVIDIA tasks

These are not re-badged B200 tasks. Shape sets, baseline numbers, dispatch
tables and promotion floors do not carry across architectures — a MetaX task
must be re-captured on MetaX, and its baseline taken from the deployed MetaX
call chain rather than upstream SGLang `main`. Both tasks here use a
`binary_api` baseline against the installed packages.

## Scope of this index

No %-of-GPU threshold was applied, so there is no "dropped < 3.0%" list. These
two operators are the ones covered here; the rest of the MetaX capture is
untriaged, not rejected.

This index covers only the two tasks tabulated above. At least one further MetaX
task directory exists in the tree (`qwen3_8b__fused_add_rmsnorm_metax`) and is
**not** described here — its selection evidence has not been reconciled against
this capture, so do not read this file as a complete list of `arch = "c500"`
tasks. Enumerate them from `config.toml`.
