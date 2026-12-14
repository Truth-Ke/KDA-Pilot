# RLCR Round 10 notes (tracked copy)

This is the tracked copy of the Round-10 (review-phase) work record required
by AC-8. The loop's canonical summary lives under gitignored
`.humanize/rlcr/2026-12-14_15-40-59/round-10-summary.md`; the loop's write
hook forbids a second `*-summary.md` outside the loop directory, so this
tracked copy uses the `notes` name.

## Round objective

Preserve the completed audit-record mainline objective and fix the one P2 and
three P3 review-phase documentation-accuracy findings without changing
evidence, ranking, ownership, or verdicts.

## What was implemented

1. **P2 profiling-tool probe container.**
   `llm/docs/metax_kernel_optimization_rules.md` §8 now labels the tool table
   as the **non-deployment C500 probe** (`kezengxiang_sglang` @ `10.201.6.8`,
   2026-12-10; MACA `3.10.1.11`, mcoplib `0.4.13`), explicitly not the C550
   deployment (`10.140.158.130`; MACA `3.10.0.10.dsv41`, mcoplib `0.4.15`),
   and requires a C550 re-check before relying on the list. The 1300–1333 GB/s
   copy / 1267–1586 GB/s GEMM bounds are likewise labeled C500-probe numbers
   to re-measure on the deployment.
2. **P3 router near-miss citation.** The matrix/handoff sentence now says:
   NV's CUDA `moe_route_warp` is gated to `num_expert_group > 1` with a
   `sigmoid` scoring check (`topk.py:2121-2136`); the alternative
   `moe_route_radix4` is the ROCm/AITER `elif _use_aiter:` branch (`:2237`),
   env-gated by `SGLANG_K3_RADIX4_TOPK` (`:2253-2254`) and K3-specialized
   (`:2259-2264`), so neither applies. The handoff row first cell now names
   `moe_route_radix4`. Verification checks #35/#36 changed from symbol
   presence to `ckrange` gates (167 checks unchanged); the regenerated log
   observes `2253` (env gate) and `2121` (warp gate).
3. **P3 process pointer.** The MACA `3.10.1.11` contrast pointer in
   `docs/process.md` now resolves to `docs/gap_matrix.md:101-102` (the real
   "(0.5.19, MACA 3.10.1.11) is non-deployment contrast only" sentence), not
   the blank line 97.
4. **P3 dossier-coverage claim.** `docs/process.md`'s "deliverables match
   task.yaml" is qualified: one Gate-0 dossier for the sole unowned
   non-trivial gap (GAP-MOE-01), the GAP-IDX-01 dossier retained as an
   OWNED-direction reference, and GAP-MOE-02 as no-action (<0.05%). Added a
   **Dossier coverage** note to `docs/handoff.md` §1 making the same
   acceptance point explicit.

## Files changed

- Modified: `llm/docs/metax_kernel_optimization_rules.md`,
  `docs/gap_matrix.md`, `docs/handoff.md`, `docs/verify_claims.sh`,
  `docs/verification_log.md`, `docs/process.md`.
- Created: `docs/rlcr_round10_notes.md`.

## Validation

Positive gates (actual exits):

- `bash docs/collect_provenance.sh --check` → `PROVENANCE_CHECK_OK`, exit 0.
- `bash docs/verify_claims.sh` → 167 checks, 0 failures, exit 0; rows #35/#36
  observe the radix4 env gate at 2253 and the warp gate at 2121.
- `python3 docs/check_citation_coverage.py` → 71/71 covered, 71/71 hashed,
  `CITATION_COVERAGE_OK`, exit 0.
- `python3 docs/check_handoff_table.py` → 14×5, exit 0.
- `python3 docs/check_matrix_section2.py` → 8×5, exit 0.

Negative gates (temp copies, shared trees untouched): the three standing
tests (MISSING path, mutated hash, mutated pattern) all exit 1 with the
recorded diagnostics.

## Remaining items

- Codex review of this round is pending. No task is deferred. No GPU, service
  action, remote write, or benchmark was performed.

## BitLesson Delta

Action: none. Lesson IDs: NONE (the knowledge base is empty;
`humanize:bitlesson-selector` returned `LESSON_IDS: NONE`).
