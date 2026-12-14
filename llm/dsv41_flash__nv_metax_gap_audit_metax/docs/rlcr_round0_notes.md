# RLCR Round 0 notes (tracked copy)

This is the tracked copy of the Round-0 work record required by AC-8. The
loop's canonical summary lives under gitignored
`.humanize/rlcr/2026-12-14_15-40-59/round-0-summary.md`; the loop's write
hook forbids a second `*-summary.md` outside the loop directory, so this
tracked copy uses the `notes` name.

## Round objective

AC-1 (provenance pinned/hashed/reproducible) + AC-2 (both-side evidence and a
labeled evidence grade; every retained claim re-checked). CPU-only.

## What was implemented

1. **Provenance freeze** — `docs/collect_provenance.sh` generated
   `docs/evidence_index.md`: NV `03f956ea`, MX `a5817cbe`, the 11-file staged
   `git diff --cached --stat`, the MX working-tree `MM` files, sha256+bytes
   for the cited sources, MetaX-KernelWiki `738a126`, and reproduction
   commands.
2. **Claim re-verification** — `docs/verify_claims.sh` re-checked the cited
   symbols and emitted `docs/verification_log.md`. It found one stale
   citation (`_prefill_score_budget_bytes` → `_DEEP_GEMM_SCORE_BUDGET_BYTES`),
   corrected in the IDX-01 dossier and recorded in the reconciliation table.
3. **Matrix provenance paragraph** — `docs/gap_matrix.md` §0 points at the
   evidence index/verification log and states the shared-tree caveat.
4. **Process log** — `docs/process.md` records the RLCR start, the
   `:max` → `:xhigh` effort adaptation, and the round-0 commands/results.

## Validation

- `bash docs/collect_provenance.sh` twice → identical hash rows.
- `bash docs/verify_claims.sh` → 86 checks, 0 failures at Round 0.
- No GPU, no service action, no remote write; NV/MX trees only read.

## Round-0 review outcome

The RLCR Codex review marked the round ADVANCED but incomplete: AC-1/AC-2
needed a re-pin to `03f956ea` after an external NV pull, exhaustive citation
coverage, exact-symbol checks, and the ownership/dossier/ranking/handoff/
process/no-op closure. Those items were addressed in Round 1; see
`docs/rlcr_round1_notes.md` and the current deliverables.

## BitLesson Delta

Action: none. Lesson IDs: NONE. The knowledge base was empty at Round 0; the
stale-citation drift is captured in `docs/verification_log.md` instead.
