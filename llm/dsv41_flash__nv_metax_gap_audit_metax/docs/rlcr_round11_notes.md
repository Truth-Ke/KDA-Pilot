# RLCR Round 11 notes (tracked copy)

This is the tracked copy of the Round-11 (review-phase) work record required
by AC-8. The loop's canonical summary lives under gitignored
`.humanize/rlcr/2026-12-14_15-40-59/round-11-summary.md`; the loop's write
hook forbids a second `*-summary.md` outside the loop directory, so this
tracked copy uses the `notes` name.

## Round objective

Preserve the completed audit-record mainline objective and fix the one P2 and
two P3 review-phase accuracy/robustness findings without changing evidence,
ranking, ownership, or verdicts.

## What was implemented

1. **P2 prior-evidence hash-prefix label.** The four mctlassEx hashes were
   described as "10-hex prefixes"; only `35bb2c9725` is 10 hex, while
   `6809b894`, `55043afb`, and `772bb7e5` are 8 hex. Changed to "8–10-hex" in
   `docs/dossier_moe_down_gemm_sum_epilogue.md` §0.1, `docs/handoff.md` §0,
   `docs/process.md:251`, and `docs/rlcr_round9_notes.md`. The "full sha256
   not captured" caveat is unchanged.
2. **P3 stale no-op scan record.** `docs/noop_integrity.md` §3 quoted two
   hits at `process.md:262`/`:429`. The stated scan now returns three prose
   hits at `process.md:267` (`NO_MATCHES` explanatory text), `:434`
   (coordinator-approved read-only SSH identity probe), and `:460` (the
   Round-6 attestation sentence itself). Updated the heading to Round 11, the
   hit count, the quoted output, and the bullets; `docs/*.sh` still contain
   no matches.
3. **P3 `MX/NV:` citation form.** `docs/check_citation_coverage.py` now
   matches `(NV|MX)(/(MX|NV))?` and expands both trees (deduplicating the
   same-tree case). The dossier's line-134
   `MX/NV: srt/layers/moe/moe_runner/flashinfer_trtllm.py` citation is now
   validated. Normal coverage stays 71/71. Temp-copy negative test: mutate
   that citation to `..._XYZ.py` → `unresolved path ... for MX` and `... for
   NV`, exit 1.

## Files changed

- Modified: `docs/dossier_moe_down_gemm_sum_epilogue.md`, `docs/handoff.md`,
  `docs/process.md`, `docs/rlcr_round9_notes.md`, `docs/noop_integrity.md`,
  `docs/check_citation_coverage.py`.
- Created: `docs/rlcr_round11_notes.md`.

## Validation

Positive gates (actual exits):

- `bash docs/collect_provenance.sh --check` → `PROVENANCE_CHECK_OK`, exit 0.
- `bash docs/verify_claims.sh` → 167 checks, 0 failures, exit 0.
- `python3 docs/check_citation_coverage.py` → 71/71 covered, 71/71 hashed,
  `CITATION_COVERAGE_OK`, exit 0.
- `python3 docs/check_handoff_table.py` → 14×5, exit 0.
- `python3 docs/check_matrix_section2.py` → 8×5, exit 0.
- The stated no-op scan returns exactly three prose hits at
  `process.md:267/434/460`.

Negative gates (temp copies, shared trees untouched): the three standing
tests (MISSING path, mutated hash, mutated pattern) and the new `MX/NV:`
typo test all exit 1 with the recorded diagnostics.

## Remaining items

- Codex review of this round is pending. No task is deferred. No GPU, service
  action, remote write, or benchmark was performed.

## BitLesson Delta

Action: none. Lesson IDs: NONE (the knowledge base is empty;
`humanize:bitlesson-selector` returned `LESSON_IDS: NONE`).
