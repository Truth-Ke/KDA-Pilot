# RLCR Round 12 notes (tracked copy)

This is the tracked copy of the Round-12 (review-phase) work record required
by AC-8. The loop's canonical summary lives under gitignored
`.humanize/rlcr/2026-12-14_15-40-59/round-12-summary.md`; the loop's write
hook forbids a second `*-summary.md` outside the loop directory, so this
tracked copy uses the `notes` name.

## Round objective

Preserve the completed audit-record mainline objective and fix the P1
evidence-manifest rendering defect and the P2 `ckdiff` fail-closed gap
without changing evidence, ranking, ownership, or verdicts.

## What was implemented

1. **P1 unescaped manifest pipe.** `docs/collect_provenance.sh`
   `emit_manifest()` interpolated `git ... show ... | sha256sum` into the
   manifest command cell without escaping the pipe; 103 of 104 rows parsed as
   6 cells. The NV/MX command cells now use `${cmd//|/\\|}`, and
   `docs/evidence_index.md` was regenerated. An escape-aware split confirms
   **104 manifest rows, all 5 cells**; `--check` remains
   `PROVENANCE_CHECK_OK`. Hashes and byte counts are unchanged.
2. **P2 `ckdiff` both-missing false PASS.** `diff -q` over two failing
   process substitutions exits 0, so a path absent from both trees printed
   `PASS: SAME`. `ckdiff()` now runs `git cat-file -e` on both sides first;
   an either-side missing path yields `FAIL: missing file (NV=... MX=...)`
   and `FAIL` is incremented. `docs/verification_log.md` was regenerated
   (167 checks, 0 failures); the eight `SAME` rows now show the cat-file
   guards in the command column.
3. **Negative test.** Temp-copy `verify_claims.sh` with the `gate_topk.py`
   ckdiff path changed to `gate_topk_XYZ.py` → `FAIL: missing file (NV=0
   MX=0)`, `Failures: 1`, exit 1.

## Files changed

- Modified: `docs/collect_provenance.sh`, `docs/evidence_index.md`,
  `docs/verify_claims.sh`, `docs/verification_log.md`, `docs/process.md`.
- Created: `docs/rlcr_round12_notes.md`.

## Validation

Positive gates (actual exits):

- `bash docs/collect_provenance.sh --check` → `PROVENANCE_CHECK_OK`, exit 0;
  manifest 104 rows, all 5 cells.
- `bash docs/verify_claims.sh` → 167 checks, 0 failures, exit 0.
- `python3 docs/check_citation_coverage.py` → 71/71 covered, 71/71 hashed,
  `CITATION_COVERAGE_OK`, exit 0.
- `python3 docs/check_handoff_table.py` → 14×5, exit 0.
- `python3 docs/check_matrix_section2.py` → 8×5, exit 0.

Negative gates (temp copies, shared trees untouched): the four standing
tests (MISSING path, mutated hash, mutated pattern, `MX/NV:` typo) and the
new ckdiff both-missing test all exit 1 with the recorded diagnostics.

## Remaining items

- Codex review of this round is pending. No task is deferred. No GPU, service
  action, remote write, or benchmark was performed.

## BitLesson Delta

Action: none. Lesson IDs: NONE (the knowledge base is empty;
`humanize:bitlesson-selector` returned `LESSON_IDS: NONE`).
