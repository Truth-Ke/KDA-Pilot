# Baseline source / provenance — GAP-IDX-01 (Gate 1)

Status: CPU-side record written 2026-12-14 during the W2a parked window. No
GPU work; no SGLang import at benchmark time.

## Baseline kind: binary/API (rules §4)

The deployed consume score operator is the prebuilt DeepGEMM wheel op
`deep_gemm.int8_mqa_logits` (no checkable source). The baseline adapter calls
that exact deployed API through a task-local wrapper; we do **not** claim a
source baseline.

| item | value | source |
|---|---|---|
| op | `deep_gemm.int8_mqa_logits` | `flat_index_logits_tiles` (`MX index_logits.py:72-140`, int8 call `:121`) |
| wheel | `deep_gemm 0.6.0+maca3.10.0.4.dsv41torch2.10` | container 49477 dist-info |
| signature (live) | `(q, kv: tuple, weights, cu_seq_len_k_start, cu_seq_len_k_end, clean_logits=False, backend='maca_c', schedule_meta=None)` | `docs/run_log.md` |
| loaded package path | `/opt/conda/lib/python3.10/site-packages/deep_gemm` | container |
| no compact output | live signature has **no `max_seqlen_k`** | `docs/run_log.md` |
| int8 epilogue | `Int8MqaPolicy`: INT4/int32, 16x16x16 int8 MMA (xcore1004), exact int ReLU, fp32 weighted pair FMA, TF32 cross-quad reduce, kv scale after | `mqa_dtype_policy.hpp:67-142,235-338`, `mqa_epilogue.hpp:60-84`, `mqa_reduce.hpp:28-48`, `nonpaged/dense_kv128.hpp:193-260` |
| header hashes | see `docs/run_log.md` | read-only, container 49477 |
| live call-site hashes | `scoring.py ec492849…`, `index_logits.py 480a4039…`, `dense_blocks.py 1cb20209…` (P0c; consume +3 lines) | `docs/run_log.md` |

## Baseline adapter (task-local)

`bench/adapter.py` will call the baseline op with the same operands and
current stream as production:

```
deep_gemm.int8_mqa_logits(q, (k_payload, k_scale), w_eff,
                          starts=0, ends=lens, clean_logits=False)
```

For a **single request** (`start=0`) the installed wheel's global-column
output coincides with request-relative columns; the adapter gathers the
baseline values at the candidate columns for the A/B. The deployed
`flat_index_logits_tiles` row tiling (`_DEEP_GEMM_SCORE_BUDGET_BYTES =
512 << 20`) is reproduced for the aggregate rows (`rows=1024` tile at
`lc=131,072`); per-tile rows are reported.

## Candidate

`solution/candidate_scores.py` (mcTriton, WIP). It is a **new kernel**, not a
copy of a CUDA baseline; the copy-baseline rule does not apply. The candidate
is validated against the deployed op and an independent torch oracle.

## Pending assets

The MetaX benchmark template named by the rules
(`standalone_metax_benchmark_template.py`, `metax_bench_common/`) and
`platforms/metax.py` are not in this worktree snapshot. Resolve them before
running `bench/benchmark.py`; do not silently substitute the NVIDIA template
(`docs/gap0.md` §9).
