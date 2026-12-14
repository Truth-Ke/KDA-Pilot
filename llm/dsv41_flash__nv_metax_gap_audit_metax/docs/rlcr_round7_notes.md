# RLCR Round 7 notes (tracked copy)

This is the tracked copy of the Round-7 (review-phase) work record required
by AC-8. The loop's canonical summary lives under gitignored
`.humanize/rlcr/2026-12-14_15-40-59/round-7-summary.md`; the loop's write hook
forbids a second `*-summary.md` outside the loop directory, so this tracked
copy uses the `notes` name.

## Round objective

Preserve the audit-record mainline objective and reconcile the five
review-phase findings (1×P1, 2×P2, 2×P3) without changing measured shares or
creating a competing candidate.

## What was implemented

1. **P1 GAP-IDX-01 ownership.** `prompt.md:24-29` names
   `prefill_sparse_attn (P0c + P1 consume)`, and the report §12.9 Phase-2
   table (line 1555) assigns prefill consume/publish top-k to `kda-idxscores`
   → `prefill-sparse-attn-c550` Phase 2. GAP-IDX-01 (consume-pass score
   contraction) is therefore **OWNED** by `prefill_sparse_attn` (P1 consume).
   Removed it from `docs/gap_matrix.md` §1 (five rows remain); marked it
   OWNED in matrix §2, `docs/handoff.md` §1, `docs/ownership_map.md`,
   `docs/rank_recompute.md` (prior 0.34 kept only as a reference), and the IDX
   dossier header. Withdrew the proposed new task
   `dsv41_flash__indexer_consume_candidate_scan_metax`; the dossier is now a
   Gate-0 reference for the owner. A coordinator split, if wanted, is an
   explicit split to the owner's scope, not an audit-proposed task.
2. **P2 MoE dossier fp32/bf16.** Re-read the pinned NV source: the
   `accumulator` is fp32, but `tl.atomic_add` targets `C`, and
   `NV: srt/layers/moe/moe_runner/triton_utils/fused_moe.py:660` allocates
   `out_hidden_states = torch.empty_like(hidden_states)` (bf16). Dossier §3
   now states each per-expert contribution is rounded to bf16; §6 keeps the
   fp32-per-token / one-bf16-cast design as a deliberate divergence. Added
   verification check #167 (appended after §3 so existing check numbers stay
   stable; 167 checks total).
3. **P2 MetaX reference docs.** `platforms/`, `platforms/metax.py`,
   `platforms/NOTICE.md`, `llm/docs/metax_bench_common/`,
   `standalone_metax_benchmark_template.py`, and
   `external/metax-profile-skill/` are absent at HEAD/base (only
   `external/MetaX-KernelWiki` exists). `llm/docs/metax_dependencies.md`,
   `llm/docs/metax_kernel_optimization_rules.md`, and the related
   `llm/docs/metax_env_snapshot.md` sections mark them optional/base-ref
   artifacts; the dependency verify loop now skips absent directories.
4. **P3 static guard.** Removed the `g="__global__""|plan"` fixed-string
   alternation branch (it could not match an alternation-based catch-all) and
   narrowed the closing claim to the enforced `def `/`class ` checks.
5. **P3 kda-tasks root.** Added
   `KDA_TASKS_ROOT=${KDA_TASKS_ROOT:-/home/tk/work_new/data/kda-tasks}` and
   converted the nine §3 `ckfile` rows to use it.

## Files changed

- Modified: `docs/gap_matrix.md`, `docs/handoff.md`, `docs/ownership_map.md`,
  `docs/rank_recompute.md`, `docs/dossier_prefill_consume_candidate_scan.md`,
  `docs/dossier_moe_down_gemm_sum_epilogue.md`, `docs/verify_claims.sh`,
  `docs/collect_provenance.sh`, `docs/evidence_index.md`,
  `docs/verification_log.md`, `docs/process.md`,
  `llm/docs/metax_dependencies.md`,
  `llm/docs/metax_kernel_optimization_rules.md`,
  `llm/docs/metax_env_snapshot.md`.
- Created: `docs/rlcr_round7_notes.md`.

## Validation

Positive gates (actual exits):

- `bash docs/collect_provenance.sh --check` → `PROVENANCE_CHECK_OK`, exit 0;
  manifest 104 rows = 54 NV + 49 MX + 1 mcoplib (the manifest table only; the
  earlier `106 = 55 + 50 + 1` grep also counted the §1 tree-revision rows).
- `bash docs/verify_claims.sh` → 167 checks, 0 failures, exit 0 (the new
  check observes NV `fused_moe.py:660`).
- `python3 docs/check_citation_coverage.py` → 71/71 covered, 71/71 hashed,
  `CITATION_COVERAGE_OK`, exit 0.
- `python3 docs/check_handoff_table.py` → 14×5, exit 0.
- `python3 docs/check_matrix_section2.py` → 8×5, exit 0.

Negative gates (temp copies, shared trees untouched):

- MISSING path → exit 1, `PROVENANCE_CHECK_FAILED: manifest contains MISSING
  rows`.
- Mutated hash → exit 1, `PROVENANCE_CHECK_FAILED: recorded manifest differs
  from current content`.
- Mutated pattern → exit 1, `Failures: 1`.

## Remaining items

- Codex review of this round is pending. No task is deferred. No GPU, service
  action, remote write, or benchmark was performed.

## BitLesson Delta

Action: none. Lesson IDs: NONE. The knowledge base is empty; the
exact-path/exact-symbol discipline is encoded in the gates and the process
log.
