# RLCR Round 9 notes (tracked copy)

This is the tracked copy of the Round-9 (review-phase) work record required
by AC-8. The loop's canonical summary lives under gitignored
`.humanize/rlcr/2026-12-14_15-40-59/round-9-summary.md`; the loop's write hook
forbids a second `*-summary.md` outside the loop directory, so this tracked
copy uses the `notes` name.

## Round objective

Preserve the completed audit-record mainline objective and fix the P2
review-phase finding without changing evidence, ranking, ownership, or
verdicts.

## What was implemented

1. **P2 prior-evidence provenance pin.** The GAP-MOE-01 dossier §0.1 and
   `docs/handoff.md` §0 cited the sibling
   `dsv41_flash__moe_down_gemm_epilogue_metax/docs/gap0.md` at fixed lines.
   Those lines resolve only at commit
   `b4fceaa89a35e19cff97491ad607ebbf8e4cecfb` ("llm: add GAP-MOE-01 Gate 0
   docs and Gate 1A plan baseline"); the live tip is `a60cc80` at audit time,
   where lines 60/64/197 are blank or unrelated.
   - Every `gap0.md` line citation now carries `@b4fceaa` (e.g.
     `gap0.md@b4fceaa:60,197,377`).
   - Both docs now give the reproduction command
     `git -C <follow-up task dir> show b4fceaa89a35e19cff97491ad607ebbf8e4cecfb:llm/dsv41_flash__moe_down_gemm_epilogue_metax/docs/gap0.md`
     and state that the inline 8–10-hex hash prefixes/sizes are the primary
     provenance, while the pinned commit is the navigation baseline.
   - The handoff's follow-up deliverable list is labeled as live worktree
     paths, not the citation baseline.
   - Verified all 11 cited lines at the pin (60, 61, 64, 65, 142, 155, 173,
     197, 377, 379, 380) with read-only sibling `git show`; each line carries
     the claimed artifact and hash prefix.

## Files changed

- Modified: `docs/dossier_moe_down_gemm_sum_epilogue.md`, `docs/handoff.md`,
  `docs/process.md`.
- Created: `docs/rlcr_round9_notes.md`.

## Validation

Positive gates (actual exits):

- `bash docs/collect_provenance.sh --check` → `PROVENANCE_CHECK_OK`, exit 0.
- `bash docs/verify_claims.sh` → 167 checks, 0 failures, exit 0.
- `python3 docs/check_citation_coverage.py` → 71/71 covered, 71/71 hashed,
  `CITATION_COVERAGE_OK`, exit 0.
- `python3 docs/check_handoff_table.py` → 14×5, exit 0.
- `python3 docs/check_matrix_section2.py` → 8×5, exit 0.

Negative gates (temp copies, shared trees untouched): the three standing
tests (MISSING path, mutated hash, mutated pattern) all exit 1 with the
recorded diagnostics.

## Remaining items

- Codex review of this round is pending. No task is deferred. No GPU, service
  action, remote write, or benchmark was performed; the sibling worktree was
  read-only.

## BitLesson Delta

Action: none. Lesson IDs: NONE (the knowledge base is empty;
`humanize:bitlesson-selector` returned `LESSON_IDS: NONE`).
