# Semantics and K-layout audit — GAP-IDX-01 candidate-only consume score

Status: CPU-only, source-grounded audit written 2026-12-14. **This document
was written by the implementation agent from the cited headers and source; it
is not an independent Codex agent review.** The RLCR reviewer rechecks the
citations. No GPU work, no service action, no remote write.

Wheel headers on container 49477 (MACA 3.10.0.10, mcopool 0.4.15); full
hashes in `docs/run_log.md`:

| header | sha256 prefix |
|---|---|
| `include/kernels/mqa/mqa_dtype_policy.hpp` | `ffe7dc3e…` |
| `include/kernels/mqa/mqa_epilogue.hpp` | `59d72dc0…` |
| `include/kernels/mqa/mqa_reduce.hpp` | `aecfb15e…` |
| `include/kernels/mqa/nonpaged/dense_kv128.hpp` | `5adf95cd…` |

## Claim / evidence table

| # | claim | evidence | confidence | status |
|---|---|---|---|---|
| 1 | per-head int8 dot with int32 accumulation, K=128, `16x16x16` int8 MMA on xcore1004 | `mqa_dtype_policy.hpp:67-142` (`Int8MqaPolicy`, `Accum = INT4`) | high | **proven** from the header |
| 2 | exact integer ReLU per head before the head weight | `mqa_dtype_policy.hpp:67-142` (`relu_pair`), `:235-338` (`mqa_weight_acc_pair`) | high | **proven** from the header |
| 3 | fp32 weighted FMA per head, fused as a pair FMA | `mqa_dtype_policy.hpp:235-338`; `nonpaged/dense_kv128.hpp:193-260` | high that a fused pair FMA is used | **pair order is an assumption**: modeled as adjacent heads `fma(relu[h0],w[h0], fma(relu[h1],w[h1], partial))`; the header does not expose the source-level order |
| 4 | four head quads, each partial rounded to TF32 (RNE), then a TF32 MMA cross-quad sum | `mqa_reduce.hpp:28-48` (`mqa_quad_reduce_tf32`), `mqa_epilogue.hpp:60-84` | high that a TF32 MMA performs the cross-quad sum | **sequential order is an assumption**: modeled quad 0→3; a TF32 MMA may use a pairwise tree (the `quad_reduce` micro-test makes the order observable) |
| 5 | per-position K scale applied once, after the cross-head reduction | `mqa_epilogue.hpp:60-84` (`reduce_and_scale`), `nonpaged/dense_kv128.hpp:193-260` | high | **proven** from the header |
| 6 | Q scale is per (row, head) and folded into `w_eff`; no separate Q scale reaches the op | `main_norm_rope.cuh:770-789`; `MX scoring.py:176-206` | high | **proven** from the header + call site |
| 7 | int8 K cache slot is 132 B per page (128 B payload + 4 B fp32 scale); the gathered operand is contiguous `payload [n,128]` + `scales [n]` | `fp4_indexer.py:29` (`INDEX_K_INT8_SLOT_BYTES`); `dsv4_fp4_index_k_cache.py:168-199`; `deepseek_v4_memory_pool.py:954-984` | high | **proven** from the source (tree `15ec9fce0`, clean) |
| 8 | masking: invalid candidate columns are `-inf`; valid means block ≥ 0, `pos < lens`, `pos < lc`, and the kernel also needs `pos < k_columns` | `docs/gap0.md` §2.2; `bench/candidate_index.valid_slot`; `solution/contract.py` | high | **proven** behavior; the `pos < k_columns` guard was added in round 2 (BS-1) |
| 9 | candidate gate `candidate_width * 2 <= lc`; 8K/15,360 ineligible, `lc >= 32,768` eligible | NV `candidate_scores.py:80-90`; `docs/gap0.md` §3 | high | **proven** from the reference + deployed checkpoint |
| 10 | the deployed full-width output beyond `lens` is garbage; the consume selection masks it | `docs/gap0.md` §2.3; `dense_blocks.py` consume tile | high | **proven** from the call chain |
| 11 | installed wheel writes global flat-KV columns; single request `start=0` is unaffected; mixed batches are unsafe | `indexer_score_stream` `docs/gate1.md:110-139`; `docs/gap0.md` §2.3 | medium-high | **proven** on the wheel for the tested batches; the candidate path stays single-request-guarded |

## Required changes and integration status

| change | status |
|---|---|
| Model the exact fp32 pair FMA instead of separate mul/add rounding | **done** in `bench/correctness.py` (round 1), with the order recorded as an assumption |
| Add a TF32/quad-order micro-test that fails if the rounding mode or order changes | **done** in `bench/correctness.py` (round 1) |
| Reject `lc > k_columns` and mask `pos < KCOLS` in the kernel | **done** in `solution/contract.py` and `solution/candidate_scores.py` (round 2) |
| Use fp32-rounded weights in all CPU models | **done** (round 1) |
| Make the kernel epilogue bitwise-aligned with the modeled order | **not done**; the kernel uses `tl.sum`. This is disclosed, and the comparison falls back to mask/ULP/selected-score-multiset (`docs/benchmark_method.md`) |
| Measure `E_baseline_oracle` on the assigned GPU and freeze the order/tolerance | **BLOCKED: coordinator GPU slot**; first Gate 1 action |
| Re-hash the live container tree and wheel headers at the next window | **BLOCKED: coordinator container window** |

## K-layout summary

- Cache slot: `[page_size * 128 payload | page_size * 4 fp32 scale]`, 132 B per
  slot (`fp4_indexer.py`, `INDEX_K_INT8_SLOT_BYTES`).
- Gathered operand: `gather_int8_index_k` allocates dense
  `payload int8 [n,128]` and `scales float32 [n]`; both returned views are
  contiguous (`dsv4_fp4_index_k_cache.py:168-199`).
- The candidate ABI's contiguous `[columns,128]` + `[columns]` assumption is
  therefore correct; no per-row contiguous copy is introduced.
