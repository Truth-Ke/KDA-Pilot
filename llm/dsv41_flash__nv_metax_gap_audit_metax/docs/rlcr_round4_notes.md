# RLCR Round 4 notes (tracked copy)

This is the tracked copy of the Round-4 work record required by AC-8. The
loop's canonical summary lives under gitignored
`.humanize/rlcr/2026-12-14_15-40-59/round-4-summary.md`; the loop's write hook
forbids a second `*-summary.md` outside the loop directory, so this tracked
copy uses the `notes` name.

## Round objective

Close AC-8/T12: add the tracked Round-3 record, point the Round-2 notes to it,
and make the three negative-test procedures reproducible from the process log;
then rerun all gates and commit docs-only.

## What was implemented

1. **Tracked Round-3 record.** Added `docs/rlcr_round3_notes.md` (objective,
   B6/B7/B8 changes, files, validation at `2dce6b7`, remaining items,
   BitLesson Delta). `docs/rlcr_round2_notes.md` now points to it.
2. **Reproducible negative-test record.** Appended a `Round 3 finalization`
   subsection to `docs/process.md` with the exact temp-copy procedure for all
   three tests: the MISSING path (rename one MX path, explicit diagnostic), the
   mutated hash (`d96e5cda...` → 64 zeros), and the mutated pattern
   (`FUSE_SUM_ALL_REDUCE: tl.constexpr` → `..._XYZ`, unique → `Failures: 1`).
   Observed exits and stderr/`Failures` lines are recorded.
3. **Queued fix.** Restored "other sessions' in-flight edits included" to the
   evidence-index §3 recorded heading and regenerated the index.

## Files changed

- Modified: `docs/process.md`, `docs/collect_provenance.sh`,
  `docs/evidence_index.md`, `docs/verification_log.md`,
  `docs/rlcr_round2_notes.md`.
- Created: `docs/rlcr_round3_notes.md`, `docs/rlcr_round4_notes.md`.
- `.humanize/` remains gitignored/untracked.

## Validation at the Round-4 commit

Positive gates (actual exits):

- `bash docs/collect_provenance.sh` twice → identical excluding
  `Recorded at (UTC)`.
- `bash docs/collect_provenance.sh --check` → `PROVENANCE_CHECK_OK`, exit 0.
- `bash docs/verify_claims.sh` → `Checks run: 166`, `Failures: 0`, exit 0.
- `python3 docs/check_citation_coverage.py` → 69/69 covered, 69/69 hashed,
  `CITATION_COVERAGE_OK`, exit 0.
- `python3 docs/check_handoff_table.py` → `HANDOFF_TABLE_OK (14 rows, 5
  columns)`, exit 0.
- `python3 docs/check_matrix_section2.py` → `MATRIX_SECTION2_OK (8 rows,
  5 columns)`, exit 0.

Negative gates (temp copies, shared trees untouched):

- MISSING path → exit 1, `PROVENANCE_CHECK_FAILED: manifest contains MISSING
  rows`.
- Mutated hash → exit 1, `PROVENANCE_CHECK_FAILED: recorded manifest differs
  from current content`.
- Mutated pattern → exit 1, `Failures: 1`.

## Remaining items

- Codex review of this round is pending. No task is deferred; the tracked notes chain continues in `docs/rlcr_round5_notes.md` and `docs/rlcr_round6_notes.md`.

## BitLesson Delta

Action: none. Lesson IDs: NONE. The knowledge base is empty; the
recorded-claim-vs-artifact discipline is encoded in the checkers and the
process log.
