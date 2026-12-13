# KDA-Pilot task: nv->metax operator gap audit (CPU-only)

You are auditing `/home/tk/work_new/data/nv_sglang` against the deployed
`/home/tk/work_new/metax_sglang` (0.5.22) for DeepSeek-V4.1-Flash W4A8 on
MetaX C550. **CPU-only: no GPU, no service start/stop, no remote writes.**

Read first:
1. `/home/tk/work_new/data/nv_to_metax_migration.md` (the coordinator's
   verified matrix; do not repeat its rows as new findings).
2. `/home/tk/work_new/data/mcoplib_deep_opt.md`, `mcflashinfer_hw_brief.md`,
   `special_patterns_brief.md`, `dsv41_flash_metax_v0522_report.md` (§12.9,
   §12.10, §12.26), `AI-Infra-Auto-Driven-SKILLS/README.md`.
3. `llm/docs/metax_kernel_optimization_rules.md` (candidate routes: mcTriton
   for norm/RoPE/elementwise/reduction/layout; MCTlassEx/Base for GEMM;
   hand-written CUDA-C++ is not a candidate route; xcore1004 has no LDS_TRANS
   and MACA swizzle mask semantics differ).

Method:
- Diff the dsv4/attention, layernorm, quantization, moe, distributed modules
  file by file (`diff -r` on the two `python/sglang/kernels/ops` trees, plus
  `srt/layers/attention/dsv4`). For each difference, record nv file:line,
  metax file:line, whether metax has an equivalent under another name, and
  the production trace share if known.
- Exclude directions already owned by: qk_norm_rope (candidate_006/007),
  indexer_mask_topk (F1), rmsnorm_quant_prefill (_PREFILL; MoE quant),
  indexer_score_stream (indexer_k + index_score_reduce), prefill_sparse_attn
  (P0c + P1 consume), decode_attn (union/512), mhc_pre (F), comm_overlap (C7).
  If a gap overlaps an owner, mark it "OWNED" and name the owner; do not
  produce a competing candidate.
- Rank the unowned gaps by trace share x estimated speedup x portability
  (mcTriton/MCTlass vs blocked).
- Deliver `docs/gap_matrix.md` and Gate 0 dossiers for the top 2 unowned gaps:
  call chain, baseline identity, candidate route, expected share/speedup,
  correctness envelope, risks (MACA swizzle/mask, NaN, accumulation order),
  and the exact evidence needed on the C550 container.

Hard rules: no fabricated evidence; no GPU/service; no duplicate candidate;
cite file:line; write everything under this task's docs/; keep it CPU-only
until the coordinator assigns a GPU slot. End with `docs/handoff.md` naming
owners for each gap and asking the coordinator to schedule any new task.
