# RLCR Round 6 notes (tracked copy)

This is the tracked copy of the Round-6 (review-phase) work record required
by AC-8. The loop's canonical summary lives under gitignored
`.humanize/rlcr/2026-12-14_15-40-59/round-6-summary.md`; the loop's write hook
forbids a second `*-summary.md` outside the loop directory, so this tracked
copy uses the `notes` name.

## Round objective

Preserve the audit-record mainline objective and fix the seven review-phase
findings (2×P2, 5×P3) without changing scope or verdicts.

## What was implemented

1. **P2 no-op attestation.** `docs/noop_integrity.md` §3 now records the
   actual scan output (two prose hits) and discloses the single
   coordinator-approved read-only SSH identity probe of 10.201.6.8; no
   GPU/service/write/rsync command was executed.
2. **P2 exact-path coverage.** `docs/check_citation_coverage.py` now resolves
   every citation to an exact tree-relative path (full path or unique `.../`
   suffix) and keys coverage/hashes by `(tree, full_path)`. Result: **70
   exact paths, 70 covered, 70 hashed**, `CITATION_COVERAGE_OK`, exit 0.
   `docs/gap_matrix.md` §0 states 70/70.
3. **P3 environment wording.** Appended a reconciliation: SGLang wheel build
   tag `maca3.10.1.13`; host MACA SDK `3.10.1.11`; mcoplib `0.4.13`
   (`Build_Maca_Version 3.9.0.31`). C500 / NON-DEPLOY.
4. **P3 metadata citation/exact symbol.** Matrix §4 now cites
   `NV: ...:29,299,534` and `MX: ...:27,289,469`; the checks use
   `^class ExpandPrefillCausally:` (observed at 29/27, not `...Result`).
5. **P3 int8 range.** Matrix §2/§4 now cite `int8_kernel.py:64-106` (the
   `per_token_quant_int8` body; no leak into the group-quant kernel at 112).
6. **P3 handoff checker.** `docs/check_handoff_table.py` now splits cells
   escape-aware, checks the exact five header names, requires non-empty
   column 5, and cross-references every `gap_matrix.md` §1 gap ID. Result:
   `HANDOFF_TABLE_OK (14 rows, 5 columns)`, exit 0.
7. **P3 script portability.** Both scripts take
   `NV_ROOT`/`MX_ROOT`/`MCOPLIB_ROOT`/`TASK_DIR`/`WIKI` from the environment
   with defaults; `TASK_DIR` defaults to the script's parent; scratch uses
   `mktemp` (no `/tmp/ck_content.$$`).

## Files changed

- Modified: `docs/gap_matrix.md`, `docs/verify_claims.sh`,
  `docs/collect_provenance.sh`, `docs/check_citation_coverage.py`,
  `docs/check_handoff_table.py`, `docs/noop_integrity.md`, `docs/process.md`,
  `docs/evidence_index.md`, `docs/verification_log.md`.
- Created: `docs/rlcr_round5_notes.md`, `docs/rlcr_round6_notes.md`.

## Validation

Positive gates (actual exits):

- `bash docs/collect_provenance.sh` twice → identical excluding
  `Recorded at (UTC)`; `--check` → `PROVENANCE_CHECK_OK`, exit 0.
- `bash docs/verify_claims.sh` → 166 checks, 0 failures, exit 0; metadata
  rows #130/#131 observe the exact class at 29/27.
- `python3 docs/check_citation_coverage.py` → 70/70 covered, 70/70 hashed,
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

- Codex review of this round is pending. No task is deferred.

## BitLesson Delta

Action: none. Lesson IDs: NONE. The knowledge base is empty; the
exact-path/exact-symbol discipline is encoded in the gates and the process
log.
