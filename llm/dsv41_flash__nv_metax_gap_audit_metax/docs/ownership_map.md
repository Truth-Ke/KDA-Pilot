# Ownership map — eight sibling tasks (re-checked 2026-12-14)

Method: read-only `sed -n`/`grep -n` over each sibling KDA-Pilot worktree at
audit time. Quotes are verbatim from the cited file:line. Folder paths are the
worktree root + task directory. **No new candidate is produced against any
OWNED direction; none of the eight owners loses scope.**

| # | owner task | sibling folder | quoted line (file:line) | owned surface | audit boundary |
|---|---|---|---|---|---|
| 1 | `qk_norm_rope` (candidate_006/007) | `/home/tk/work_new/data/KDA-Pilot-worktrees/dsv41_flash__qk_norm_rope_metax-20261211-224908-1950604/llm/dsv41_flash__qk_norm_rope_metax` | `prompt.md:26` "the guard; int32 `swa_loc` unreachable). candidate_006 fixes both: int32/int64"; `docs/gate3_request.md:190` "candidate_007 improvement if needed; candidate_006 is frozen for this" | Q-lora RMSNorm + per-head RoPE + `q_out.copy_` (candidate_007); KV norm+RoPE+paged store (candidate_006) | The audit adds no QK/QKV norm+RoPE candidate; matrix §2 marks the direction OWNED. |
| 2 | `indexer_mask_topk` (F1) | `/home/tk/work_new/data/KDA-Pilot-worktrees/dsv41_flash__indexer_mask_topk_metax-20261211-231518-1983356/llm/dsv41_flash__indexer_mask_topk_metax` | `STATUS.md:15` "- **Call sites**: `candidate_blocks.select_candidate_block_mask` (decode mask" | Decode mask → native top-k; NV radix-select port; mask/keep semantics | The audit adds no decode selection/mask candidate. |
| 3 | `rmsnorm_quant_prefill` (`_PREFILL`; MoE quant) | `/home/tk/work_new/data/KDA-Pilot-worktrees/dsv41_flash__rmsnorm_quant_prefill_metax-20261211-231518-1983364/llm/dsv41_flash__rmsnorm_quant_prefill_metax` | `STATUS.md:13` "M=16384 (profiled); the fused kernel itself is 613.9 us vs the 808 us"; `STATUS.md:52` "- Scope: single-instance only; the path is not gated by is_cp_active, PD/DCP" | Fused RMSNorm+INT8 prefill; MoE activation/quant | The audit adds no quant/RMSNorm fusion candidate. |
| 4 | `indexer_score_stream` (indexer_k + index_score_reduce) | `/home/tk/work_new/data/KDA-Pilot-worktrees/dsv41_flash__indexer_score_stream_metax-20261211-231518-1983402/llm/dsv41_flash__indexer_score_stream_metax` | `docs/handover.md:16-18` "- **Task**: `indexer-score-stream-c550` — DSV4.1 prefill int8 indexer score path ... indexer_k chain" | `indexer_k`, `index_score_reduce`, the int8 published score stream | GAP-IDX-01 (the consume-pass score contraction) is P1 consume and belongs to `prefill_sparse_attn`; this row keeps the published score stream only. |
| 5 | `prefill_sparse_attn` (P0c + P1 consume) | `/home/tk/work_new/data/KDA-Pilot-worktrees/dsv41_flash__prefill_sparse_attn_metax-20261211-231518-1983434/llm/dsv41_flash__prefill_sparse_attn_metax` | `STATUS.md:48` "now this task owns the **prefill-side indexer selection/writeback** (consume" | P0c AOT publish + P1 consume selection/writeback **and the consume-pass score contraction (GAP-IDX-01)** | GAP-IDX-01 is inside P1 consume (`prompt.md:24-29`; report §12.9 `kda-idxscores` Phase 2). The Gate-0 dossier is a reference for this owner; no new task and no competing candidate. |
| 6 | `decode_attn` (union/512) | `/home/tk/work_new/data/KDA-Pilot-worktrees/dsv41_flash__decode_attn_metax-20261211-231603-1989011/llm/dsv41_flash__decode_attn_metax` | `STATUS.md:18` "## 2026-12-11 23:16–23:35 — KDA-Pilot resume: mcTlass union / 512 port re-verified on 49152 GPU3" | Decode attention kernel/config surface (mcTlass union-KV, 512) | The audit adds no decode-attention candidate. |
| 7 | `mhc_pre` (F) | `/home/tk/work_new/data/KDA-Pilot-worktrees/dsv41_flash__mhc_pre_metax-20261211-231603-1989036/llm/dsv41_flash__mhc_pre_metax` | `STATUS.md:4` "**bitwise INT8 epilogue validated; Gate 3 requested (single-switch E) with" | mHC pre/post epilogue + combine-input quant (F) | The audit adds no mHC candidate. |
| 8 | `comm_overlap` (C7) | `/home/tk/work_new/data/KDA-Pilot-worktrees/dsv41_flash__comm_overlap_metax-20261211-231603-1989073/llm/dsv41_flash__comm_overlap_metax` | `STATUS.md:1` "# STATUS — comm-overlap-c550 (MCCL AllReduce exposure, decode)" | TP8 collective/overlap design (C7) | The fused TP all-reduce stays C7; it is not bundled into GAP-MOE-01 or the vendor ask. |

## Ownership note — GAP-IDX-01 belongs to `prefill_sparse_attn` (P1 consume)

The task prompt (`prompt.md:24-29`) names `prefill_sparse_attn (P0c + P1
consume)`, and the report §12.9 Phase-2 table assigns prefill consume/publish
top-k to `kda-idxscores` → `prefill-sparse-attn-c550` Phase 2. GAP-IDX-01 is
the consume-pass **score contraction** (full compressed-KV width →
`topk_blocks × 8` candidate width), so it is inside P1 consume and is
**OWNED** by `prefill_sparse_attn`. The Gate-0 dossier
`docs/dossier_prefill_consume_candidate_scan.md` is retained as a reference
for that owner; this audit proposes no new task and no competing candidate.
`indexer_score_stream` keeps `indexer_k + index_score_reduce` (the published
score stream) only. If the coordinator wants the score contraction separated
from P1 consume, that is an explicit coordinator split to the owner's scope,
not an audit-proposed task. The same note appears in `docs/gap_matrix.md` §2
and `docs/handoff.md` §1.

## Non-competing statement

- Every ranked gap in `docs/gap_matrix.md` §1 is either UNOWNED with a
  proposed owner/action or N/A for the deployed model/backend; GAP-IDX-01 is
  OWNED (`prefill_sparse_attn` P1 consume) and is not ranked.
- No OWNED direction received a competing candidate in this audit; the
  GAP-IDX-01 dossier is an owner reference, not a task proposal.
- The eight owners' scopes are unchanged; the only clarification is that
  `prefill_sparse_attn`'s P1 consume includes the consume-pass score
  contraction, per the prompt and report cited above.
