# Final adversarial audit — independent Codex review (BLOCKED-VENDOR package)

Date: 2026-12-14. CPU-only. Codex model `deepseek-v41-flash-1017:max`,
reasoning effort `max`, duration 1861 s, exit 0. Raw log:
`.humanize/kernel-agent/codex_final_audit.log` sha256
`891d1ed2dcb74286534fdf973379556fa81959f770d2fdb7eea43db40d36e04b`.

Prompt: `.humanize/kernel-agent/codex_prompt_final_audit.md`. The reviewer was
asked to hunt for false or unqualified claims (byte-identical without the
pinned-commit qualification, unrecorded provenance exceptions, a claimed
C550/xcore1000 per-channel combine, fabricated GPU/benchmark evidence,
placeholders, Gate 2 preconditions without artifacts, dispatch gaps, and
oracle/vendor/gap0/handoff/workload/classifier inconsistencies).

**Verdict: ISSUES found and integrated.** The reviewer confirmed the terminal
state language and the no-GPU/no-benchmark non-claims, and found package
integrity, scope, and semantic-fail-open issues. Every `REQUIRED_FIXES` item
is addressed below.

## Required fixes and resolutions

1. **Stale manifest / incomplete worktree status.** Rebuilt
   `docs/evidence/artifact_manifest_20261214.json` after all edits. It now
   hashes every tracked package file and separately hashes the raw Codex logs
   retained for provenance (including the cited audit logs) in
   `cited_audit_logs` (untracked by policy). The manifest records the live
   `worktree_status`.
2. **"SHA-256 of every deliverable" overclaim.** `docs/handoff.md` now states
   the exact scope: tracked Gate 1A deliverables under `tools/`, `bench/`,
   `docs/`, plus `prompt.md`, `task.yaml`, `config.toml`, plus the cited audit
   logs; the manifest excludes itself and `.humanize/` round state. The
   "package is verified" line now lists which CPU checks pass and states that
   GPU benchmark, NCU, and model QA are not run or verified.
3. **Deployment identity.** `docs/evidence/probe_summary_49477_20261214.md`
   now qualifies the SGLang identity with the pinned `a5817cbe` snapshot, the
   pinned blob `e10aa7a4...` plus the recorded two-line patch reconstructing
   `528dd238...`, and the shared-checkout drift to `15ec9fce`. The `gap0.md`
   comparison-table shorthand is fixed.
4. **GPU/no-GPU contradiction.** `docs/status_resume_20261214.md` is labeled
   historical W1/W2a context, not Gate 1A evidence; its `mx-smi` pre-check and
   `HASH_MATCH` lines are marked reported-not-verified, with no raw output
   packaged. `tools/audit_no_gpu.py` (schema v2) counts such files as
   `historical`, counts unbackticked prose as `statement` rather than
   `quotation`, and reports all four counts; only `attempted` fails the audit.
   The Gate 1A no-GPU statements in `gap0.md`/`handoff.md` are scoped to
   Gate 1A.
5. **External measured numbers.** The 432.1 ms / 5,042.9 µs / 1.17 % /
   132.7 µs / 1,372 GB/s / 101 % numbers are now labeled "reported external
   (kda-router2 Gate 0), unverified in Gate 1A; no raw trace packaged" in
   `gap0.md`, `handoff.md`, `vendor_request...`, `workloads.md`, and
   `plan_gate1_gate3.md`; `bench/workloads.json` records the same in
   `fixed.measurement_provenance` and `note`, and the validator enforces the
   wording. `workloads.md` now says there is no row-level measured latency,
   not that no measured number exists.
6. **M=8,368 arithmetic.** `docs/workloads.md` now shows
   `599,818,240 B` / `599.818 MB`. `tools/validate_workloads.py` parses the
   document table and recomputes every row from `M*7*5120*2`, so the document
   arithmetic is machine-checked, not only the manifest hash.
7. **Classifier fail-closed repro and pins.** A missing
   `repro.standalone_repro_path` is now `INSUFFICIENT_EVIDENCE` with exit 2,
   not a GO. The header, wrapper, and fatbin independent pins are required in
   addition to the wheel pin; missing pins are `INSUFFICIENT_EVIDENCE`.
8. **Classifier semantic checks and fixture scope.** Scale layouts are matched
   on whole tokens (negated `not_per_channel`/`not_1d` fails); pybind exports
   must be identifier-shaped combine entry points (`no_combine`/`not_combine`
   fails); synthetic/placeholder provenance is rejected in normal mode. The
   repository's synthetic fixtures reach their designed positive path only
   under the explicit test-only `--allow-test-fixtures` flag, and the docs
   state that a GO under that flag is not evidence. The re-entry checklist
   scopes the claim to JSON-type and layout/pin validation, not binary or
   callable validation.
9. **Graph-capture rules.** `gate2_harness_spec.md`, `plan_gate1_gate3.md`,
   `gap0.md`, the vendor request §5.3, and the dispatch/fallback matrix now
   separate exact/fast-staged (bitwise replay) from fast-atomic (measured
   at-most-one-ULP replay bound, never bitwise), with an Arm A fallback when
   the mode rule is missed. The vendor request §6 "measured" wording is
   qualified as reported external/unverified.
10. **Oracle hardening.** `tools/golden_oracle.py` now rejects unknown
    contracts, requires an `out` buffer for `accumulate=True`, requires the
    exact `(num_tokens*topk,)` flattened `topk_weights` length, and rejects
    non-unit contract-A weights at the high-level wrappers. Six new tests
    cover these paths.
11. **Plan §11.4 citation and vendor terminology.** The stale "report §11.4
    serving shapes" sentence is gone from `plan_gate1_gate3.md`; the vendor
    request labels the reference equation as contract A and adds the contract
    B equation, uses `fast-staged`/`fast-atomic`, and the "combine API exists"
    wording is explicitly C600U/blockwise.
12. **Process log.** The stale `(pending)` audit markers are resolved to
    completed entries, the manifest count is updated in the final checks
    section, and `docs/process.md` is now part of
    `tools/check_consistency.py`'s document set (with a documented exemption
    because the log quotes the placeholder patterns it checks).

## Verification of the integrated package

The final check run (recorded in `docs/process.md` P-111 and the evidence
JSONs) covers: the full stdlib unittest suite, the pinned-commit citation
verifier, the workload validator with document arithmetic, the no-GPU scope
audit (four classifications), the artifact manifest, and the consistency
checker over all package documents.

No GPU command, service action, vendor contact, kernel candidate, benchmark,
or fabricated evidence was used in Gate 1A. The terminal state remains
**BLOCKED-VENDOR**: no usable C500/C550 (`xcore1000`) per-channel int8xint4
combine surface is currently available.
