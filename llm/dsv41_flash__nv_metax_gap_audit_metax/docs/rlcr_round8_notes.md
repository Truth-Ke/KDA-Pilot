# RLCR Round 8 notes (tracked copy)

This is the tracked copy of the Round-8 (review-phase) work record required
by AC-8. The loop's canonical summary lives under gitignored
`.humanize/rlcr/2026-12-14_15-40-59/round-8-summary.md`; the loop's write hook
forbids a second `*-summary.md` outside the loop directory, so this tracked
copy uses the `notes` name.

## Round objective

Preserve the completed audit-record mainline objective and fix the two P3
review-phase findings without changing evidence, ranking, ownership, or
verdicts.

## What was implemented

1. **P3 manifest row count.** The final-round records said `106 rows = 55 NV +
   50 MX + 1 mcoplib`, but the grep also counted the §1 tree-revision rows.
   The evidence-index manifest table has **104 rows = 54 NV + 49 MX + 1
   mcoplib**, matching the `NV_FILES`/`MX_FILES` arrays (54/49 entries).
   Corrected `docs/rlcr_round7_notes.md` and the Round-7 block in
   `docs/process.md`. The historical Round-1 entry remains as recorded; it is
   already marked superseded by the earlier Manifest count correction.
2. **P3 tautological sha256 gate.** `docs/check_citation_coverage.py` now
   parses the `NV_FILES`/`MX_FILES` arrays from
   `docs/collect_provenance.sh` as the audited path universe, resolves each
   NV/MX citation against that set, and then intersects the resolved
   citations with the sha256 rows in `docs/evidence_index.md`. A
   cited-but-unhashed path now fails independently of path resolution; the
   `UNHASHED exact paths` branch is reachable.

## Files changed

- Modified: `docs/check_citation_coverage.py`, `docs/process.md`,
  `docs/rlcr_round7_notes.md`.
- Created: `docs/rlcr_round8_notes.md`.

## Validation

Positive gates (actual exits):

- `bash docs/collect_provenance.sh --check` → `PROVENANCE_CHECK_OK`, exit 0;
  manifest 104 rows = 54 NV + 49 MX + 1 mcoplib.
- `bash docs/verify_claims.sh` → 167 checks, 0 failures, exit 0.
- `python3 docs/check_citation_coverage.py` → 71/71 covered, 71/71 hashed,
  `CITATION_COVERAGE_OK`, exit 0 (resolution now uses the audited arrays, not
  the hash index).
- `python3 docs/check_handoff_table.py` → 14×5, exit 0.
- `python3 docs/check_matrix_section2.py` → 8×5, exit 0.

Negative gates (temp copies, shared trees untouched):

- Standing: MISSING path → exit 1, `PROVENANCE_CHECK_FAILED: manifest
  contains MISSING rows`; mutated hash → exit 1, `PROVENANCE_CHECK_FAILED:
  recorded manifest differs from current content`; mutated pattern → exit 1,
  `Failures: 1`.
- New coverage gate: remove the NV `fused_moe.py` sha256 row → `hashed: 70`,
  `UNHASHED exact paths: NV:
  python/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe.py`, exit 1.
- New resolution gate: mutate the citation to `fused_moe_XYZ.py` →
  `unresolved path ... for NV`, exit 1.

## Remaining items

- Codex review of this round is pending. No task is deferred. No GPU, service
  action, remote write, or benchmark was performed.

## BitLesson Delta

Action: none. Lesson IDs: NONE (the knowledge base is empty;
`humanize:bitlesson-selector` returned `LESSON_IDS: NONE`).
