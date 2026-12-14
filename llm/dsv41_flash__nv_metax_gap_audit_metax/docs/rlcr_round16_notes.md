# RLCR Round 16 notes (tracked copy)

This is the tracked copy of the Round-16 (review-phase) work record required
by AC-8. The loop's canonical summary lives under gitignored
`.humanize/rlcr/2026-12-14_15-40-59/round-16-summary.md`; the loop's write
hook forbids a second `*-summary.md` outside the loop directory, so this
tracked copy uses the `notes` name.

## Round objective

Preserve the completed audit-record mainline objective and fix the P2
evidence-attribution error in the GAP-MOE-01 dossier's Triton-GEMM fallback
clause without changing evidence, ranking, ownership, or verdicts.

## What was implemented

1. **P2 Triton-GEMM speed attribution.** The §5 route item 3 claimed the
   Triton GEMM fallback "is slower than the mctlass auto kernel at every
   measured prefill shape (`moe-gemm-c550` Gate 2)". That Gate 2 window
   (`moe-gemm-c550/STATUS.md`, `stopwindow_results.md` §8–11) swept only
   mctlassEx `GEMM_W4A8_*` keys against mctlassEx auto (nine valid keys
   0.26–0.93x) and never benchmarked the Triton `invoke_fused_moe_kernel`
   path; §8 item 4 already treats that speed as unmeasured. The clause now
   says the fallback speed is **not measured** in this audit, with a pointer
   to §8 item 4 and the Gate 2 scope. The flag-off recommendation still rests
   on the §2.1 unsupported output layout.

## Files changed

- Modified: `docs/dossier_moe_down_gemm_sum_epilogue.md`, `docs/process.md`.
- Created: `docs/rlcr_round16_notes.md`.

## Validation

Positive gates (actual exits):

- `bash docs/collect_provenance.sh --check` → `PROVENANCE_CHECK_OK`, exit 0.
- `bash docs/verify_claims.sh` → 167 checks, 0 failures, exit 0.
- `python3 docs/check_citation_coverage.py` → 71/71 covered, 71/71 hashed,
  `CITATION_COVERAGE_OK`, exit 0.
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
