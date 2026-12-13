# KDA-Pilot task: prefill consume candidate-only scoring (GAP-IDX-01)

CPU-only Gate 0 first. No GPU, no service start/stop, until the coordinator
assigns a 128K trace slot.

Read first:
1. `/home/tk/work_new/data/KDA-Pilot-worktrees/dsv41_flash__nv_metax_gap_audit_metax-20261213-232322-3082255/llm/dsv41_flash__nv_metax_gap_audit_metax/docs/dossier_prefill_consume_candidate_scan.md`
2. same task's `docs/gap_matrix.md` (row GAP-IDX-01) and `docs/handoff.md`.
3. nv `python/sglang/kernels/ops/attention/dsv4/candidate_scores.py:12-132`
   and `srt/layers/attention/dsv4/v41_indexer/scoring.py:473-513`.
4. deployed `MX: srt/layers/attention/dsv4/v41_indexer/dense_blocks.py:445-465`,
   `scoring.py:301-316`, `kernels/ops/attention/dsv4/index_logits.py:72,121`.
5. `llm/docs/metax_kernel_optimization_rules.md`.

Immediate work (CPU): derive the candidate-only scoring golden formula (score
only `topk_blocks*8` columns instead of full compressed-KV width) and the
scale/accumulation semantics vs the deployed full-width int8 path; check the
`candidate_width*2 <= lc` gate (lc>=32768; 8K/15K ineligible); write
`docs/gap0.md` with the exact estimate, the 128K trace/counter evidence
needed (single request long1; never 8x128K), and a go/no-go. Do NOT modify
`topk_among_blocks`/selection (owned by prefill_sparse_attn P1); coordinate
with indexer_score_stream (owns the score stream).

No GPU/service action until the coordinator says so. Candidates must be
mcTriton/MCTlass; nv candidate_scores.py is a bf16/torch structural reference.
