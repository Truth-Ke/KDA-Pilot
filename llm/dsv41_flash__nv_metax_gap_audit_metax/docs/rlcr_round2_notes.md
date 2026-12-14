# RLCR Round 2 notes (tracked copy)

This is the tracked copy of the Round-2 work record required by AC-8. The
loop's canonical summary lives under gitignored
`.humanize/rlcr/2026-12-14_15-40-59/round-2-summary.md`; the loop's write hook
forbids a second `*-summary.md` outside the loop directory, so this tracked
copy uses the `notes` name.

## Round objective

Re-pin all MX evidence to the immutable snapshot `c6d3d9efa` (parent
`a5817cbea`), make both audit gates fail-closed and every recorded command
self-contained, and repair the remaining AC-1/AC-2/AC-7/AC-8/AC-9 records.

## What was implemented

1. **MX snapshot pinning** — both scripts use full SHAs
   (NV `03f956eadd1956662cf85080dd2d64cd6a078ad2`, MX base
   `a5817cbea75f11e59446c912f2d70145ad81a9af`, MX snapshot
   `c6d3d9efa888f358f3c19e9bfd57dfdf04b556da`), assert
   `MX_SNAPSHOT^ == MX_BASE`, and read MX via `git show`. The live tree
   (`15ec9fce0` on `release/v1.0.0-local`) is an external observation.
2. **Manifest count** — duplicate NV `moe_fused_gate.py` removed; exactly
   103 rows = 53 NV + 49 MX + 1 mcoplib, 103 unique, 0 MISSING.
3. **Fail-closed gates** — `verify_claims.sh` exits 1 on failures;
   `collect_provenance.sh` rejects MISSING; negative tests in temp copies
   confirm exit 1.
4. **Command provenance** — `ckrange`/`ckcount` command columns include the
   pinned input; no stray `grep ... -`; exact patterns replace the two
   catch-alls; a static guard rejects the old catch-alls.
5. **Recursive absence proof** — `git grep` over the snapshot for
   `index_score_reduce|fused_head_scores` → `(no match)`; matrix §2 cites it.
6. **Handoff repair** — five columns, explicit no-action rows, CPU-only
   sentence, `check_handoff_table.py`.
7. **Process/no-op/notes** — process correction, `docs/noop_integrity.md`
   snapshot-vs-live update, `docs/rlcr_round1_notes.md`.

## Validation at the Round-2 commit (`b80de6e`)

- `bash docs/collect_provenance.sh --check` → `PROVENANCE_CHECK_OK`, exit 0.
- `bash docs/verify_claims.sh` → 166 checks, 0 failures, exit 0.
- `python3 docs/check_citation_coverage.py` → 69/69 covered, 69/69 hashed.
- `python3 docs/check_handoff_table.py` → `HANDOFF_TABLE_OK (14 rows, 5
  columns)`, exit 0.
- Negative: mutated hash → `PROVENANCE_CHECK_FAILED: recorded manifest
  differs from current content`, exit 1; mutated pattern → 1 FAIL row, exit 1.

## Remaining review items after Round 2

The Round-2 review found: B6 (evidence index lost the audit-time 11-file stat
and M/MM/?? blocks; §4/§6 documented a live-tree MX `sha256sum` that does not
reproduce the snapshot hashes), B7 (matrix §2 scope note split the eight-row
table), and B8 (`--check` exited silently on MISSING; no tracked Round-2
notes). Round 3 restores the blocks and snapshot commands, moves the scope
note, makes the MISSING path explicit, and adds this file. See `docs/rlcr_round3_notes.md` for the Round-3 record.

## BitLesson Delta

Action: none. Lesson IDs: NONE. The knowledge base is empty; the
recorded-vs-artifact discipline is encoded in the checkers and the process log.
