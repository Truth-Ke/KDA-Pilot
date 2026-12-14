# RLCR Round 1 notes (tracked copy)

This is the tracked copy of the Round-1 work record required by AC-8. The
loop's canonical summary lives under gitignored
`.humanize/rlcr/2026-12-14_15-40-59/round-1-summary.md`; the loop's write hook
forbids a second `*-summary.md` outside the loop directory, so this tracked
copy uses the `notes` name.

## Round objective

Close the Round-0 Codex review gaps G1–G9 and blocking issues B1–B3; bring
AC-1…AC-9 to a passing committed check with no deferral. CPU-only.

## What was implemented

1. **NV provenance re-pinned** — `docs/collect_provenance.sh` hashes/greps NV
   via `git show 03f956ea:<path>`; the evidence index records the external NV
   `pull: Fast-forward` to `900b5d7b0`.
2. **Verification harness** — 165 exact-symbol checks (0 failures) covering the
   dossiers, §3 prior evidence, §4 `diff -q` pairs, GAP-SCHED-01, and both
   sides of the eight OWNED directions; `docs/check_citation_coverage.py`
   matched every cited path to a check and a hash (69/69 + 69/69).
3. **Ownership** — `docs/ownership_map.md` with eight sibling folder paths and
   verbatim quotes; matrix §2 and handoff §1 carry the coordination note.
4. **GAP-MOE-01** — dossier §0.1 + handoff §0 record the four mctlassEx
   prefixes/sizes and the explicit "not re-probed this run" sentence; state
   remains RE-OPENED / vendor-pending / conditional NO-GO; AR stays C7.
5. **GAP-IDX-01** — dossier §8 AC-5 checklist with line references.
6. **Ranking** — `docs/rank_recompute.md`; GAP-HYG-01 priority set to 0.
7. **Handoff/process/no-op** — type column and definitive actions; process log;
   `docs/noop_integrity.md`; tracked Round-0 notes at
   `docs/rlcr_round0_notes.md`.

## Validation at the Round-1 commit (`fbb4041`)

- `bash docs/collect_provenance.sh --check` → `PROVENANCE_CHECK_OK` (at the
  then-current live MX tree `a5817cbe`).
- `bash docs/verify_claims.sh` → 165 checks, 0 failures.
- `python3 docs/check_citation_coverage.py` → 69/69 covered and hashed.
- Eight §4 files `diff -q` SAME; rank deltas within rounding.
- No GPU, service action, remote write, or benchmark.

## External MX drift after the Round-1 commit

An external session created the WIP commit
`c6d3d9efa888f358f3c19e9bfd57dfdf04b556da` (parent
`a5817cbea75f11e59446c912f2d70145ad81a9af`) at 2026-12-14 16:20:14 +0800 from
the audited working tree, then checked out `release/v1.0.0-local` at
`6cbf08f726a97924f9c5f486799ca991dd297d46` and cherry-picked (seven unmerged
paths during the review). The live branch subsequently advanced to
`15ec9fce0b85d212032e3f543e00a51efec835c7`. This is not a task write, but it
invalidated the live-HEAD guard in both gates; Round 2 re-pins all MX evidence
to `c6d3d9efa`.

## Remaining review items

The Round-1 review listed M1–M7 (duplicate NV manifest row/counts, 31
command records without their input, two catch-all checks, missing recursive
absence proof, malformed handoff table, missing round-1 notes, process/no-op
inconsistency) and B4/B5 (live-tree gate failure, non-fail-closed gates).
Round 2 addresses them; see `docs/rlcr_round2_notes.md` if present.

## BitLesson Delta

Action: none. Lesson IDs: NONE. The knowledge base is empty; the snapshot-pin
and fail-closed lessons are encoded in the scripts and the process log.
