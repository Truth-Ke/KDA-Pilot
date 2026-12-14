# Gate 0.5 protocol — single-request 128K trace/counter

Status: **protocol only; not executed.** The coordinator owns the GPU service
window. This task never starts, stops, or signals the service. Do not run an
8×128K batch.

## Purpose

Replace the modeled 10–12.5 % consume share (and the audit's 2.8 %
flat-share estimate) with a measured share of prefill kernel time for the four
ratio-1 consume calls at `lc = 131,072`, and confirm the candidate gate inputs
(`blocks_width`, `lc_max`, request count, chunk sizes, live budget).

## Run

1. Coordinator-owned single instance, TP8, deployed 0.5.22 launch flags plus
   one counter/log switch; no other change.
2. **One request only** (`long1`), prompt as close to 131,072 server tokens as
   possible. Record the exact `#new-token`; a 128K request may arrive as
   ~133.9K (the 8K requests arrive as 8,368, +2.1 %). Record, do not assume.
3. Capture one from-scratch 128K request (and, only if the coordinator includes
   it, one 95 %-prefix warm wave as a separate tail case). Never 8×128K.
4. Record the live-tree hashes of `scoring.py`, `index_logits.py`,
   `dense_blocks.py`, `candidate_blocks.py`, and the service env.

## Counter (preferred; owner `indexer_score_stream`)

Mirror `_CAND_TOPK_STATS` with `_SCORE_TILE_STATS` in `scoring.py` or at the
two `score_tiles` call sites; env-gated atexit log
(`SGLANG_OPT_DSV4_SCORE_STATS_LOG=1`), default off, no behavior change.

Per call:

| field | meaning |
|---|---|
| `role` | `publish` / `consume` / `full_topk` |
| `layer_id`, `compress_ratio` | layer identity |
| `rows` | query rows in the call |
| `lc_max` | `max(lens_per_request)` |
| `blocks_width` | `published.blocks.shape[1]` (expect 2048) |
| `width` | score tile width |
| `bytes` | `rows * width * 4` |
| `us` | event time or timestamp |
| `sum_rows_lc` | `Σ rows × lc_row` for consume (the full-width work) |
| `sum_rows_16384` | `Σ rows × 16,384` (the candidate work) |

Per forward: request count, rows per request, chunk `#new-token`, and total
prefill kernel time. Consume calls additionally report the per-row
`compress_lens` min/max (the causal ramp inside the chunk).

## Trace (fallback / cross-check)

- `torch.profiler` per-kernel device time and call count is primary.
- `mcTracer -t api,stream` for the host/launch timeline; `mx-smi
  --show-clock/--show-power-mode/--show-dpm` for clocks.
- **No hardware counters**; do not claim per-kernel HBM bytes.
- Attribute the 8 score calls by the deterministic layer order `2,8,14`
  (full-topk), `20` (publish), `24,28,32,36` (consume), or use the counter if
  any layer is skipped.
- Record the logits allocation `[rows, width]` and the live score budget
  (512 MiB vs 2 GiB) from the trace.

## Acceptance data (all required)

1. The four consume calls at 128K have `lc_max >= 32,768` and
   `blocks_width == 2048`; record how many forwards/rows qualify.
2. `Σ rows × lc_row` versus `Σ rows × 16,384` and the measured consume share
   of prefill kernel time.
3. If the measured consume share is **< 0.5 %**, stop; record the negative and
   do not make an e2e claim.
4. Chunk sizes actually used. A from-scratch prefill aggregates to ~4.0–4.3×
   work reduction; 8× applies only to a tail chunk with all rows at
   `lc = 131,072`.
5. Whether the batch ever mixes requests (it must not for the candidate path).

## Invalid cases

| case | reason |
|---|---|
| 8×128K batch | forbidden; scales the score workspace and index pools and invalidates the share |
| mixed-request batch | the candidate path is single-request-guarded; column convention is unsafe |
| missing counter/trace | no share claim; Gate 1 stays BLOCKED |
| service controlled by this task | policy violation; the coordinator owns the window |

## Evidence table (to fill at execution; do not fabricate)

| item | value |
|---|---|
| date / window | BLOCKED |
| host / container | BLOCKED |
| live-tree hashes | BLOCKED |
| exact `#new-token` | BLOCKED |
| request count / chunk sizes | BLOCKED |
| consume calls: rows, lc_max, blocks_width | BLOCKED |
| `Σ rows×lc_row`, `Σ rows×16,384` | BLOCKED |
| consume share of prefill kernel time | BLOCKED |
| live score budget | BLOCKED |
| mixed-batch status | BLOCKED |
