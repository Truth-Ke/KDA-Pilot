# RLCR Round 13 notes (tracked copy)

This is the tracked copy of the Round-13 (review-phase) work record required
by AC-8. The loop's canonical summary lives under gitignored
`.humanize/rlcr/2026-12-14_15-40-59/round-13-summary.md`; the loop's write
hook forbids a second `*-summary.md` outside the loop directory, so this
tracked copy uses the `notes` name.

## Round objective

Preserve the completed audit-record mainline objective and fix the P3
dossier-completeness finding: add the prompt-required MACA swizzle/mask and
NaN risk bullets to both Gate-0 dossiers. No evidence, ranking, ownership, or
verdict changes.

## What was implemented

1. **GAP-IDX-01 dossier §6.** Added one risk bullet: the int8 `tl.dot`
   candidate-block gather must use an xcore1004-legal layout (the MACA brief
   records no `LDS_TRANS` and differing swizzle/mask semantics;
   `docs/process.md:35-36`) and preserve the deployed mask contract (invalid
   positions → `-inf`, `-1`/duplicate blocks never scored). Non-finite
   Q/K/scales/weights have no stated contract; the candidate must match
   `int8_mqa_logits`'s behavior and §7's golden-formula test must include a
   non-finite input case.
2. **GAP-MOE-01 dossier §7.** Added one risk bullet: the mctlassEx epilogue
   must use an xcore1004-legal output layout (same `LDS_TRANS`/swizzle/mask
   caveat), apply the same token/column mask as NV's `c_mask`
   (`token_mask & offs_cn < N`) so `-1`/non-local expert slots contribute
   nothing, and match the deployed `moe_sum_reduce`'s NaN/Inf propagation
   (no sanitization unless the baseline has it), with a non-finite model-QA
   case.
3. **Coverage unchanged.** No new NV:/MX: citations were added; coverage
   remains 71/71 covered and 71/71 hashed.

## Files changed

- Modified: `docs/dossier_prefill_consume_candidate_scan.md`,
  `docs/dossier_moe_down_gemm_sum_epilogue.md`, `docs/process.md`.
- Created: `docs/rlcr_round13_notes.md`.

## Validation

Positive gates (actual exits):

- `bash docs/collect_provenance.sh --check` → `PROVENANCE_CHECK_OK`, exit 0.
- `bash docs/verify_claims.sh` → 167 checks, 0 failures, exit 0.
- `python3 docs/check_citation_coverage.py` → 71/71 covered, 71/71 hashed,
  `CITATION_COVERAGE_OK`, exit 0.
- `python3 docs/check_handoff_table.py` → 14×5, exit 0.
- `python3 docs/check_matrix_section2.py` → 8×5, exit 0.

Negative gates (temp copies, shared trees untouched): the four standing tests
(MISSING path, mutated hash, mutated pattern, `MX/NV:` typo) all exit 1.

## Remaining items

- Codex review of this round is pending. No task is deferred. No GPU, service
  action, remote write, or benchmark was performed.

## BitLesson Delta

Action: none. Lesson IDs: NONE (the knowledge base is empty;
`humanize:bitlesson-selector` returned `LESSON_IDS: NONE`).
