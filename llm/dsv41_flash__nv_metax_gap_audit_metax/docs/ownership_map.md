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
| 4 | `indexer_score_stream` (indexer_k + index_score_reduce) | `/home/tk/work_new/data/KDA-Pilot-worktrees/dsv41_flash__indexer_score_stream_metax-20261211-231518-1983402/llm/dsv41_flash__indexer_score_stream_metax` | `docs/handover.md:16-18` "- **Task**: `indexer-score-stream-c550` — DSV4.1 prefill int8 indexer score path ... indexer_k chain" | `indexer_k`, `index_score_reduce`, the int8 score stream | GAP-IDX-01 only consumes the published scores; selection stays P1. |
| 5 | `prefill_sparse_attn` (P0c + P1 consume) | `/home/tk/work_new/data/KDA-Pilot-worktrees/dsv41_flash__prefill_sparse_attn_metax-20261211-231518-1983434/llm/dsv41_flash__prefill_sparse_attn_metax` | `STATUS.md:48` "now this task owns the **prefill-side indexer selection/writeback** (consume" | P0c AOT publish + P1 consume selection/writeback | GAP-IDX-01 is score-only; `topk_among_blocks`/selection is untouched. |
| 6 | `decode_attn` (union/512) | `/home/tk/work_new/data/KDA-Pilot-worktrees/dsv41_flash__decode_attn_metax-20261211-231603-1989011/llm/dsv41_flash__decode_attn_metax` | `STATUS.md:18` "## 2026-12-11 23:16–23:35 — KDA-Pilot resume: mcTlass union / 512 port re-verified on 49152 GPU3" | Decode attention kernel/config surface (mcTlass union-KV, 512) | The audit adds no decode-attention candidate. |
| 7 | `mhc_pre` (F) | `/home/tk/work_new/data/KDA-Pilot-worktrees/dsv41_flash__mhc_pre_metax-20261211-231603-1989036/llm/dsv41_flash__mhc_pre_metax` | `STATUS.md:4` "**bitwise INT8 epilogue validated; Gate 3 requested (single-switch E) with" | mHC pre/post epilogue + combine-input quant (F) | The audit adds no mHC candidate. |
| 8 | `comm_overlap` (C7) | `/home/tk/work_new/data/KDA-Pilot-worktrees/dsv41_flash__comm_overlap_metax-20261211-231603-1989073/llm/dsv41_flash__comm_overlap_metax` | `STATUS.md:1` "# STATUS — comm-overlap-c550 (MCCL AllReduce exposure, decode)" | TP8 collective/overlap design (C7) | The fused TP all-reduce stays C7; it is not bundled into GAP-MOE-01 or the vendor ask. |

## Coordination note — `indexer_score_stream` vs GAP-IDX-01

The task prompt names `indexer_score_stream` as owning
`indexer_k + index_score_reduce`. GAP-IDX-01 is the consume-pass **score
contraction** (full compressed-KV width → `topk_blocks × 8` candidate width).
If the coordinator reads `indexer_score_stream`'s objective ("prefill int8
indexer score path") as covering the whole score path, fold GAP-IDX-01 into
that task instead of creating `dsv41_flash__indexer_consume_candidate_scan_metax`.
The audit does not decide this in its own favor; the same note appears in
`docs/gap_matrix.md` §2 and `docs/handoff.md` §1.

## Non-competing statement

- Every ranked gap is either UNOWNED with a proposed owner/action or N/A for
  the deployed model/backend.
- No OWNED direction received a competing candidate in this audit.
- The eight owners' scopes are unchanged; the audit only asks
  `indexer_score_stream` and `prefill_sparse_attn` to coordinate with
  GAP-IDX-01, not to extend scope.
