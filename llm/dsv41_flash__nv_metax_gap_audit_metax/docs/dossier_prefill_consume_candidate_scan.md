# Gate 0 dossier — GAP-IDX-01: candidate-only scoring for the prefill consume pass

Status: **CPU-only Gate 0, source + trace evidence only. No GPU, no service
action, no code integration.** **OWNED direction**: `prefill_sparse_attn`
(P1 consume) owns it per `prompt.md:24-29` and the report §12.9 `kda-idxscores`
Phase 2; this dossier is a Gate-0 reference for that owner, not a competing
candidate, and the audit proposes no new task. Estimated 2.8 % of 128K prefill
(priority 0.34 if it were unowned; see `docs/gap_matrix.md` §2).

Tree / evidence tags follow `docs/gap_matrix.md` §0. `NV` =
`/home/tk/work_new/data/nv_sglang` @`03f956ea`; `MX` =
`/home/tk/work_new/metax_sglang` @`a5817cbe` + staged KDA patches.

## 1. Gap statement

The DSV4.1 prefill indexer runs in two passes over the compressed KV:

1. **publish**: full-width `int8_mqa_logits` scoring → block maxima →
   `topk_blocks` (2048) candidate blocks per row;
2. **consume**: the current deployment **re-scores the full compressed-KV
   width again** (`_consume_prefill_blocks` → `score_tiles`), then selects the
   final `index_topk = 512` positions among the published blocks.

NV has a structurally different consume scorer, `candidate_scores`, which
scores only `blocks.shape[1] * block_size` columns (the published candidate
blocks) and fuses `relu() * weight` head reduction and invalid-position
masking. Its gate is explicit: it applies when
`candidate_width * 2 <= lc` (`NV: kernels/ops/attention/dsv4/candidate_scores.py:80-90`),
i.e. when the candidate view is at least 2× narrower than the full width.

Two important limits of the NV reference, stated up front:

- NV's `candidate_scores` is a **bf16 / torch-score-path** implementation
  (`q.is_cuda and is_cuda()` and `q.dtype == k.dtype == weights.dtype ==
  torch.bfloat16`, `:80-90`). It is not reachable from the deployed int8
  DeepGEMM path; the NV int8 consume is also full-width
  (`NV: srt/layers/attention/dsv4/v41_indexer/dense_blocks.py:493-518`).
- Therefore this is **not a direct port**: it is an NV structural reference
  for a new int8 candidate scorer. The Gate 0 action is to measure whether
  the deployed consume pass is actually a second full-width scan with enough
  share to justify that kernel.

## 2. Call chain

### 2.1 Deployed path (metax)

```
srt/layers/attention/dsv4/v41_indexer/dense_blocks.py:171  consume_prefill(...)
  -> :301 _deep_gemm_consume_prefill(...)
  -> :311 selected = _consume_prefill_blocks(...)
  -> :445 _consume_prefill_blocks: for tile, logits in score_tiles(data, kv, width_align=block_size)
  -> :468 _consume_tile_blocks: topk_among_blocks(logits[rows, :ceil(lc/8)*8], lens, blocks, ...)
       # selection is P1-owned (prefill_sparse_attn); not part of this gap

scoring.py:301 score_tiles(...)
  -> index_logits.py:72 flat_index_logits_tiles(...)
  -> index_logits.py:95/121 int8_mqa_logits(q, kv, weights, starts, lengths, ...)
     # full width = max compressed length per tile; fp32 logits [rows, width]
```

Citations:

- `MX: srt/layers/attention/dsv4/v41_indexer/dense_blocks.py:171` `consume_prefill`;
  `:301` `_deep_gemm_consume_prefill`; `:311` the call.
- `MX: .../dense_blocks.py:445-465` `_consume_prefill_blocks` — one full-width
  `score_tiles` pass over every tile, regardless of published blocks.
- `MX: .../dense_blocks.py:468-495` `_consume_tile_blocks` — per-request
  `topk_among_blocks` on the block-aligned slice; `MX: kernels/ops/attention/dsv4/candidate_blocks.py:586`
  `topk_among_blocks` (owned by `prefill_sparse_attn` P1).
- `MX: srt/layers/attention/dsv4/v41_indexer/scoring.py:301-316` `score_tiles`
  → `MX: kernels/ops/attention/dsv4/index_logits.py:72-140`; the
  `int8_mqa_logits` import/call at `:95/:121`.
- `MX: kernels/ops/attention/dsv4/candidate_table.py:22`
  `CANDIDATE_BLOCK_SIZE = 8`.
- Task shape contract: `index_topk=512`, `candidate_topk_blocks=2048`,
  `block_size=8` (`llm/dsv41_flash__indexer_mask_topk_metax/task.yaml`; report
  §10.4.3 line 1098). Candidate width = `2048 × 8 = 16384` columns.

### 2.2 NV reference

- `NV: kernels/ops/attention/dsv4/candidate_scores.py:11-55`
  `_candidate_matmul`: one program per query row × candidate tile; loads
  `blocks[row, n // BLOCK]`, `pos = block * BLOCK + n % BLOCK`, `q` [heads, 128],
  `k` [pos, 128], `tl.dot(q, tl.trans(k))` → bf16 per-head scores.
- `:58-77` `_mask_scores`: invalid block (`-1`), `pos >= length`, `pos >=
  k.shape[0]` → `-inf`.
- `:80-90` `can_use_candidate_scores`: `candidate_width > 0`,
  `candidate_width * 2 <= lc`, CUDA, bf16, `0 < heads <= 64`, `dim == 128`.
- `:93-132` `candidate_scores`: `per_head` [rows, heads, width] bf16,
  `(per_head.relu() * weights.unsqueeze(-1)).sum(dim=1).float()`, then mask.
- Call site: `NV: srt/layers/attention/dsv4/v41_indexer/scoring.py:473-513`
  `_score_chunks`; `candidate_only = ...` at `:489`; `score_width =
  candidate_width if candidate_only else index_k.shape[0]` at `:490`;
  `s = candidate_scores(...)` at `:501`; `ChunkScores.candidate_only` at
  `:392-398`. `prefill_requests(..., candidate_blocks=...)` at
  `NV: .../scoring.py:403-415`.
- As stated in §1, this is the torch/bf16 path. NV's per-row score budget is
  keyed on `score_width` (`NV: .../scoring.py:490-498`), which is the
  structural idea to reuse.

## 3. Expected share and speedup

Measured prefill context (T2, report §12.9, 2,539 tok / 14 req):

| item | number |
|---|---:|
| publish/score GEMM (`int8_mqa_logits`) | 8 calls, 4.886 ms/step (ratio-1 5×733 µs + ratio-2 3×407 µs), 216–238 TFLOPS = 39–43 % of C550 560 TOPS |
| 15,360-token extrapolation | ~50–54 ms/step ≈ **5.6 %** of the ~961 ms prefill kernel time |
| consume torch candidate top-k (selection, P1-owned) | 56 calls [~180, 8384], k=512: 29.0 ms CPU + 13.6 ms GPU |
| decode score GEMM | 121.9 µs/step mean, 231.8 µs at M=60 = 1.11 % TPOT |

The candidate-only gate `candidate_width * 2 <= lc` with candidate width
16,384 means **only lc ≥ 32,768 qualifies**:

- 8K / 15,360-token production shapes: lc ≤ 15,360 → **ineligible**, no gain
  (must fall back to the full-width pass).
- 128K ratio-1: lc = 131,072 → candidate view is 8× narrower; ratio-2:
  lc = 65,536 → 4×; ratio-4: lc = 32,768 → 2×; ratio-128: lc = 1,024 → not
  eligible.

No production trace at 128K was captured for score attribution. Using the
15,360-token 5.6 % score-path share as the scaling proxy and assuming the
consume pass is half of it: addressable share ≈ **2.8 % of 128K prefill**;
with an assumed 2× end-to-end speedup on that pass, `Δ ≈ 1.4 %` prefill. This
is an **extrapolation** (matrix evidence grade 0.6), and the first Gate 0
action is to replace it with a measured 128K counter/trace.

## 4. Candidate route

A dedicated **int8 candidate scorer**, not a port of the bf16 file:

1. **mcTriton int8 path (preferred if supported):** one program per
   (row, candidate tile); load the int8 Q row(s), gather the candidate int8
   K rows via the published block table, `tl.dot(int8, int8)` (or the MACA
   equivalent), apply the per-token Q scale and the K block scale exactly as
   `int8_mqa_logits` does, reduce the 32 heads with `relu()*weight`, mask
   invalid positions to `-inf`, and write the [rows, candidate_width] logits.
   Fuse the `relu*weight` reduction (the deployed `int8_mqa_logits` already
   returns per-token scores; confirm where the head reduction happens in
   DeepGEMM and match its fp32 accumulation order).
2. **MCTlass narrow GEMM path (fallback):** a tiny grouped/ragged GEMM with
   K = 128, N = candidate width, M = rows; int8 A/B with the deployed scale
   layout; mcTriton epilogue for `relu*weight`, masking, and fp32 output.
3. **Guard:** only when `lc >= 2 * candidate_width` and the published blocks
   are valid; otherwise run the deployed full-width `score_tiles` unchanged.
   The selection (`topk_among_blocks`) is untouched — prefill consume
   selection stays with `prefill_sparse_attn` P1; decode selection is
   `indexer_mask_topk` F1.

Do **not** fold the selection into this kernel (prefill consume selection is
`prefill_sparse_attn` P1; decode selection is `indexer_mask_topk` F1); the
contract is score-only.

## 5. Correctness envelope

- The selected-score multiset per row must be identical to the deployed
  full-width path at the selected positions (the project's indexer
  equivalence contract: selected-score multiset identical; position set may
  differ only on exact ties).
- Logits at candidate positions: compare against the deployed
  `int8_mqa_logits` outputs on the same blocks — target bitwise; if the
  accumulation order must change, report max abs/ULP and pass the indexer
  tolerance gate before any selection test.
- Masking: block id `-1`, `pos >= length`, `pos >= lc` → `-inf`; the
  candidate width is block-aligned (`block_size=8`); rows outside the request
  are not read.
- Output dtype/layout must match `score_tiles` consumers (fp32 [rows, width]
  with the same row order and stride assumptions).
- Fallback: any shape/config outside the guard must run the deployed
  full-width path with zero behavioral change.

## 6. Risks

- **int8 dot availability in mcTriton on C550** is unverified; if only bf16
  dot is available, the candidate must dequantize Q/K (losing the bandwidth
  advantage) or go MCTlass.
- **Scale layout/accumulation order** of `int8_mqa_logits` (per-token Q scale,
  compressed-K block scales; the DeepGEMM kernel is a black box in the
  deployed wheel) — must be reverse-engineered from `index_logits.py` and
  validated numerically.
- **MACA swizzle/mask and NaN:** the int8 `tl.dot` candidate-block gather
  must use an xcore1004-legal layout (the MACA brief records no `LDS_TRANS`
  and differing swizzle/mask semantics; `docs/process.md:35-36`) and preserve
  the deployed mask contract (invalid positions → `-inf`, `-1`/duplicate
  blocks never scored). Non-finite Q/K/scales/weights have no stated
  contract; the candidate must match `int8_mqa_logits`'s behavior (mask/clamp
  as the baseline does) and §7's golden-formula test must include a
  non-finite input case.
- **Applicability is narrow** (lc ≥ 32K): 8K/15K production shapes gain
  nothing; the candidate must not regress them.
- **Candidate block quality**: published blocks are top-2048 by block max;
  the consume selection only considers those blocks, so candidate-only
  scoring is exactly equivalent to reading the same columns — but duplicate
  blocks (`-1` or repeated ids) must be handled.
- **Memory/graph**: the candidate logits are 8× smaller, but the block table
  gather and the tile schedule must stay graph-capturable; the score budget
  accounting (`_DEEP_GEMM_SCORE_BUDGET_BYTES`, `MX: srt/layers/attention/dsv4/v41_indexer/scoring.py:46`,
  passed as `budget_bytes` at `:314`; TODO for a per-forward budget at `:44-45`)
  uses width, so the candidate path should reduce the budget proportionally.
  (Citation corrected on 2026-12-14: the earlier `_prefill_score_budget_bytes`
  / `:370-401` reference does not exist in the pinned working tree; see
  `docs/verification_log.md`.)
- **No fake e2e**: the 128K score share is unmeasured; do not claim 2.8 %
  until the trace/counter exists.

## 7. Exact evidence needed on the C550 container

CPU-side first (no GPU slot needed):

1. Confirm from the deployed source/wheel that `int8_mqa_logits` is the op
   used by both publish and consume, and that consume re-reads the full width
   (already shown in source; record the exact `flat_index_logits_tiles`
   budget and tile shape for lc = 32K/64K/128K).
2. Write the golden formula: Q int8 scale (per token), K int8 scale (per
   block), head weight reduction order, dtype of the accumulator — from
   `index_logits.py` + the DeepGEMM binding.
3. Inspect mcTriton/MCTlass support for int8 dot on C550 (headers/kernels).

GPU slot (coordinator-scheduled, single instance, 128K `long1` only — **never
8×128K**):

4. Production 128K trace (or `_CAND_TOPK_STATS`-style counter extended to the
   score path): count, width, and µs/step of `flat_index_logits_tiles` in
   publish vs consume; this replaces the 2.8 % estimate. Also record the
   published `blocks.shape[1]` distribution.
5. Standalone A/B at lc = 32,768 / 65,536 / 131,072 with production candidate
   blocks: deployed full-width `int8_mqa_logits` vs the candidate-width int8
   scorer; report wall/event, bandwidth, and per-row selected-score multiset
   equality.
6. Full-shape guard test: 8K/15,360 must fall back and be bit-identical; 128K
   ratio-1/2/4 must hit the candidate path; ratio-128 must fall back.
7. Integration proof: trace marker/counter showing candidate calls > 0 at
   128K and 0 at 8K, plus model QA (≥100 prompts / GSM8K / logprob) if the
   logits are not bitwise.

## 8. AC-5 checklist (line references)

- 2.8 % labeled **extrapolated** (grade 0.6), from the 15,360-token 5.6 %
  score-path proxy — §3 table and the matrix §2 `prefill_sparse_attn` OWNED
  row; verification log check #46/#47 area.
- Gate `candidate_width * 2 <= lc` — §1 and §2.2; verification log check #46.
- 8K / 15,360-token **ineligible** — §3 bullets.
- 128K / 64K / 32K / 1K ratio mapping — §3 bullets.
- First evidence = single-request `long1` 128K trace/counter (never 8×128K) —
  §7 item 4.
- Standalone A/B at `lc = 32,768 / 65,536 / 131,072` — §7 item 5.
- Full-shape guard test (8K/15,360 fall back bit-identically; 128K
  ratio-1/2/4 hit the candidate path; ratio-128 falls back) — §7 item 6.
- Integration marker/counter (candidate calls > 0 at 128K, 0 at 8K) — §7
  item 7.
- Model QA (≥100 prompts / GSM8K / logprob) if the logits are not bitwise —
  §7 item 7.
- Score-only contract; `topk_among_blocks`/selection stays P1-owned
  (`prefill_sparse_attn`) — §4 item 3.
- Negative tests not triggered: no measured/e2e claim for 2.8 % or the 1.4 %
  delta; selection is not folded into the candidate; no 8×128K workload is
  requested anywhere.
