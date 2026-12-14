# RLCR Round 15 notes (tracked copy)

This is the tracked copy of the Round-15 (review-phase) work record required
by AC-8. The loop's canonical summary lives under gitignored
`.humanize/rlcr/2026-12-14_15-40-59/round-15-summary.md`; the loop's write
hook forbids a second `*-summary.md` outside the loop directory, so this
tracked copy uses the `notes` name.

## Round objective

Preserve the completed audit-record mainline objective and fix the two P3
citation/label mismatches in the GAP-MOE-01 dossier without changing
evidence, ranking, ownership, or verdicts.

## What was implemented

1. **P3 output-aliasing citation tree.** The §7 bullet said "nv zeroes
   `out_slice` before the GEMM" but cited only
   `MX: .../fused_moe.py:1111-1113`. Changed to "Both trees zero `out_slice`
   before the GEMM (`NV: .../fused_moe.py:956-959`;
   `MX: .../fused_moe.py:1110-1113`)"; the pinned sources place `zero_()` at
   NV 959 and MX 1113.
2. **P3 8K-profile tag.** The §2.2 baseline-identity line tagged the
   `MacaGemmMoe` `2×1,284` calls / `129.3 + 119.1 ms` as `T1`. T1 is report
   §10.4.5 (line 1206), while those figures are from report §10.4.1 (the 8K
   profile, line 975). Retagged to `report §10.4.1 line 975`; the T4
   measured-share lines are unchanged.

## Files changed

- Modified: `docs/dossier_moe_down_gemm_sum_epilogue.md`, `docs/process.md`.
- Created: `docs/rlcr_round15_notes.md`.

## Validation

Positive gates (actual exits):

- `bash docs/collect_provenance.sh --check` → `PROVENANCE_CHECK_OK`, exit 0.
- `bash docs/verify_claims.sh` → 167 checks, 0 failures, exit 0.
- `python3 docs/check_citation_coverage.py` → 71/71 covered, 71/71 hashed,
  `CITATION_COVERAGE_OK`, exit 0 (the added NV `.../fused_moe.py` citation
  resolves to the same audited path).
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
