# RLCR Round 3 notes (tracked copy)

This is the tracked copy of the Round-3 work record required by AC-8. The
loop's canonical summary lives under gitignored
`.humanize/rlcr/2026-12-14_15-40-59/round-3-summary.md`; the loop's write hook
forbids a second `*-summary.md` outside the loop directory, so this tracked
copy uses the `notes` name.

## Round objective

Restore the AC-1 evidence-index provenance blocks and snapshot-based MX
commands, repair the AC-3 matrix §2 table, make the provenance `--check`
MISSING path print an explicit failure, and complete the tracked Round-2
record.

## What was implemented

1. **Evidence-index provenance restored (B6).** `docs/evidence_index.md` §2
   carries the verbatim audit-time 11-file staged stat
   (`11 files changed, 472 insertions(+), 38 deletions(-)`) and §3 the
   M/MM/?? status (three `MM` files, two `??` modules), both labeled as
   recorded observations from `fbb4041`; §2b/§3b keep the snapshot delta and
   live status as external, not gated.
2. **MX hashing text corrected (B6).** §4 says MX hashes are immutable
   snapshot content; §6 documents
   `git -C /home/tk/work_new/metax_sglang show c6d3d9efa888f358f3c19e9bfd57dfdf04b556da:<path> | sha256sum`,
   which reproduces the recorded `candidate_blocks.py` hash
   `d96e5cda973cac22a90f4de3a827895d3b5a332c2234bc1330d441168e91c7af`.
   `docs/verify_claims.sh` header says the same.
3. **Explicit MISSING failure (B8).** `--check` captures `emit_manifest` with
   `|| true`, greps for `MISSING`, and prints
   `PROVENANCE_CHECK_FAILED: manifest contains MISSING rows`.
4. **Matrix §2 repaired (B7).** The scope note moved below the `comm_overlap`
   row and the escaped `\|` in the recursive-grep quote was restored.
   `docs/check_matrix_section2.py` validates one contiguous eight-row,
   five-column table.
5. **Round-2 record (B8).** Added `docs/rlcr_round2_notes.md`; fixed the
   Round-1 pointer; appended a `Round 2 review correction` to
   `docs/process.md`.

## Files changed

- Modified: `docs/collect_provenance.sh`, `docs/verify_claims.sh`,
  `docs/evidence_index.md`, `docs/verification_log.md`, `docs/gap_matrix.md`,
  `docs/process.md`, `docs/rlcr_round1_notes.md`.
- Created: `docs/check_matrix_section2.py`, `docs/rlcr_round2_notes.md`.

## Validation at the Round-3 commit (`2dce6b7`)

Positive gates (actual exits):

- `bash docs/collect_provenance.sh` twice → identical (excluding timestamp);
  `--check` → `PROVENANCE_CHECK_OK`, exit 0.
- `bash docs/verify_claims.sh` → 166 checks, 0 failures, exit 0.
- `python3 docs/check_citation_coverage.py` → 69/69 covered, 69/69 hashed,
  exit 0.
- `python3 docs/check_handoff_table.py` → `HANDOFF_TABLE_OK (14 rows, 5
  columns)`, exit 0.
- `python3 docs/check_matrix_section2.py` → `MATRIX_SECTION2_OK (8 rows,
  5 columns)`, exit 0.

Negative gates (temp copies, shared trees untouched): mutated hash → exit 1
with `PROVENANCE_CHECK_FAILED: recorded manifest differs from current
content`; MISSING path → exit 1 with `PROVENANCE_CHECK_FAILED: manifest
contains MISSING rows`; mutated pattern → exit 1 with `Failures: 1`. The
exact commands and mutated pattern are recorded in the Round-3 finalization
subsection of `docs/process.md`.

## Remaining review items after Round 3

The Round-3 review accepted the substantive work and requested two record
completions: a tracked Round-3 notes file (this file) and an exact,
reproducible negative-test record in `docs/process.md`. Round 4 adds this
file, records the exact temp-copy commands/outputs, and commits docs-only.
See `docs/rlcr_round4_notes.md` for the Round-4 record.

## BitLesson Delta

Action: none. Lesson IDs: NONE. The knowledge base is empty; the
recorded-claim-vs-artifact discipline is encoded in the checkers and the
process log.
