# Process log — GAP-MOE-01 down-GEMM weighted-sum epilogue

Running log of commands, outputs and decisions for this KDA-Pilot task.
Append-only. Mode: `cpu_only_gate0_first` (no GPU / service action unless the
coordinator assigns a single-GPU operator slot).

Citations: `DEPLOY` = 49477 container; `MX` = local metax_sglang 0.5.22
@`a5817cbe`; `NV` = `/home/tk/work_new/data/nv_sglang` @`03f956ea`;
`MCOPLIB` = `/home/tk/work_new/mcoplib-0.4.15`; `RULES` =
`llm/docs/metax_kernel_optimization_rules.md`.

## Session 2026-12-14 (resume from handoff) — start

### P-001 — read the handover package (CPU only)

Commands: `pwd`, `ls`, `find . -maxdepth 3 -type f`, `git status`,
`git log`, `cat` of `prompt.md`, `docs/handoff.md`, `docs/gap0.md`,
`docs/plan_gate1_gate3.md`, `docs/vendor_request_moe_down_gemm_epilogue.md`,
`docs/status_resume_20261214.md`, `task.yaml`, `config.toml`, `launch.sh`,
`docs/evidence/*`, the audit task's dossier `dossier_moe_down_gemm_sum_epilogue.md`
and `gap_matrix.md` (GAP-MOE-01 row) and `docs/handoff.md`, `RULES`
(`llm/docs/metax_kernel_optimization_rules.md`), and
`.humanize/kernel-agent/draft.md`.

Observed state (verbatim from the files, not re-probed):

- Branch `kda/dsv41_flash__moe_down_gemm_epilogue_metax-20261213-234836-3115677`;
  task files tracked by commit `57cf4df`; `docs/` (Gate 0 outputs from the
  prior session) and `.humanize/` currently untracked.
- Gate 0 complete: deployment 49477 (MACA 3.10.0.10.dsv41, SGLang 0.5.22,
  mcoplib 0.4.15) ships `MaskedGroupedGEMMCombine` /
  `mctlassExMaskedGroupGemmCombine`; only `GemmMaskedGroupedCombine<mctlassExArch3>`
  (c600u FP4/FP8 blockwise) instantiated; no xcore1000/C550 combine, no
  per-channel int8xint4 combine; deployed SGLang does not import it.
- Verdict carried in: **conditional NO-GO / RE-OPENED as vendor-extension
  feasibility**; Gate 1A is CPU/vendor-only; no GPU slot needed until the
  vendor confirms a C550 per-channel combine (Gate 2).
- Measured prize: `moe_sum_reduce_kernel<1,6>` 5,042.9 us/step = 1.17 % of
  the 432.1 ms EXTEND step at M=2,539 (38 calls x 132.7 us, 1,372 GB/s).

Decision: proceed with the KDA-Pilot flow as instructed: gen-plan -> RLCR
(scoped to CPU-only Gate 1A work; no GPU/service action). No tool in this
session has touched a GPU, the 49477 container, or any service.

## Session 2026-12-14 (resume) — KDA-Pilot flow: gen-plan

### P-002 — generate the Gate 1A implementation plan (CPU only)

Commands (all local; no GPU, no service, no SSH):

```text
humanize:gen-plan --input .humanize/kernel-agent/draft.md \
  --output .humanize/kernel-agent/refined-plan.md --direct
validate-gen-plan-io.sh --input ... --output ... --direct   # EXIT=0
draft-relevance-checker (haiku subagent)                    # RELEVANT
ask-codex.sh --codex-model deepseek-v41-flash-1017:max \
  --codex-timeout 3600 "$(cat .humanize/kernel-agent/codex_prompt_v1.md)"
```

Outcome:

- IO validation passed; relevance check returned
  `RELEVANT` (draft matches prompt.md/task.yaml/config.toml).
- Codex first-pass analysis completed successfully (exit 0, duration
  960 s; no HTTP 400 and no endpoint rejection). The merged config's
  model/effort validator printed "Unsupported codex_model
  deepseek-v41-flash-1017" and "Invalid codex_effort max" warnings, but the
  explicit caller preset was used and the call completed.
- The analysis log is
  `.humanize/kernel-agent/codex_analysis_v1.log`
  sha256 `a4350c0d0010105530adb6f32e3b9d4007bcbcde68feec32b84b228098370e3a`.
- `direct` mode was requested by the user; therefore Phase 5 convergence was
  skipped and the plan is `partially_converged` with `HUMAN_REVIEW_REQUIRED`.
  The user's standing KDA-Pilot instruction is to continue to RLCR, so the
  pending decisions carry documented defaults instead of blocking.
- Final plan: `.humanize/kernel-agent/refined-plan.md`
  sha256 `75ef898663993471d0d3c88f3c2c9bc3e2f8cb89848618e6d90bb5eeb7a1b230`,
  827 lines including the preserved original draft.
- Placeholder scan (grep for `<Plan Title>`, `<First criterion>`, `<...>`,
  `TBD`, `[To be`): the only `TBD` hit is inside the negative test that
  requires the consistency checker to reject a `TBD`; the plan itself has no
  unfilled template placeholders. 8 top-level ACs (AC-1..AC-8) plus AC-1.1.

Codex first-pass findings incorporated into the plan (verbatim themes):

- Terminal state is `BLOCKED-VENDOR`, not a candidate; static binary presence
  is not feasibility (arch, scale layout, routing, instantiation,
  reachability, ABI are independent axes).
- Exact fusion requires serialized per-token ownership or a deterministic
  finalize; atomics cannot guarantee bitwise parity with the k-ascending
  reducer.
- The `gap0.md` fp32 staging column is wrong for full top-k staging:
  `M*topk*N*4` (about 312 MB at M=2,539), not `M*N*4` (about 52 MB).
- The 1.17 % prize caps the ideal e2e gain near 1.012x; the 1.2x target is
  arithmetically impossible.
- Provenance exceptions: `fused_moe_triton_kernels.py` worktree hash
  `528dd238...` matches the deployment, while HEAD `a5817cbe` is
  `e10aa7a4...` because of a staged two-line `kernel_key` patch; local
  mcoplib is `e83f730` while the deployment is `0.4.15+g28d5782`.
- The 35-shape grid is sourced from the mhc_pre
  `scripts/official_api_compare.py` list, not from a dossier line range.
- The oracle must be pure stdlib (local Python 3.12.3 has no NumPy/Torch) and
  must carry an explicit non-claim banner.

### P-003 — independent spot checks performed while planning (CPU only)

```text
sha256sum of the eight MX files      -> all match the Gate 0 deployment hashes
git -C metax_sglang show HEAD:<file> -> fused_moe_triton_kernels.py HEAD
                                        e10aa7a4... vs worktree 528dd238...
                                        (staged kernel_key patch, 2 lines)
git -C mcoplib-0.4.15 rev-parse HEAD -> e83f730a...; 28d5782 absent locally
grep in mhc_pre official_api_compare.py -> 35 M values recovered verbatim
sha256sum mhc_pre runs/run_f02/validate_full.json ->
  df9b40bb8f4fd956ecccb3e1a97e667bfc07475e7ba6d1a79a437f7d8f7903e4
wiki query.py --operator moe --chip c550 --dtype int8 --strict  -> exit 3
wiki query.py --operator moe --chip c550 --dtype bf16 --strict  -> exit 3
wiki non-strict lead pages: api-mctlass-ex-fused-moe,
  api-mctlass-epilogue, technique-epilogue-fusion, kernels/moe
canonical Gate 2 template:
  /home/tk/work_new/data/KDA-Pilot/llm/docs/standalone_metax_benchmark_template.py
  sha256 887c31e6276f68a1e3af45a97959aadeb84ed0e9172fad959a986cc2278976c4
  (main blob b9611002dfec6e47edb2926bc1030116719dd1b2)
```

Decision: proceed to RLCR on the generated plan. CPU-only; no GPU slot, no
service action, no vendor contact, no kernel candidate.

## RLCR Round 0 — Gate 1A evidence baseline (AC-1, AC-1.1, AC-2)

Loop: `.humanize/rlcr/2026-12-14_15-55-52` (base commit
`57cf4dfd5294401ac8207bf5c86e857f031a24ff`, max 12, codex
`deepseek-v41-flash-1017:max`, timeout 5400 s, `--yolo`).

Commands and results (CPU only):

```text
python3 -m unittest tools/test_verify_gate0_evidence.py -v
  -> 5 tests OK (real spec + flipped hash + missing anchor + missing file
     + no GPU/framework imports)
python3 tools/verify_gate0_evidence.py --spec tools/gate0_citations.json \
  --json-out docs/evidence/verify_gate0_local_20261214.json \
  --md-out docs/evidence/verify_gate0_local_20261214.md
  -> overall PASS, exit 0, 9 source entries match, 3 recorded entries
     recorded_match, 3 provenance facts match
wiki query.py --operator moe --chip c550 --dtype int8 --strict   -> exit 3
wiki query.py --operator moe --chip c550 --dtype bf16 --strict   -> exit 3
wiki non-strict lead queries and get_page summaries              -> exit 0
bitlesson-selector                                               -> NONE
```

Key verification facts:

- `mx_fused_moe_triton_kernels_py`: worktree `528dd238...` matches the
  deployment; HEAD `e10aa7a4...` differs; `head_skew=True` is recorded. The
  staged patch adds `kernel_key: str = ""` and `kernel_key=kernel_key`.
- `mcoplib_moe_sum_reduce_cu`: worktree/HEAD `7abcb809...`; local HEAD
  `e83f730...`; commit `28d5782` absent locally (`absent_commit_present=false`);
  the deployment dist-info `0.4.15+g28d5782` is recorded as a
  source-consistent, binary-unverified caveat.
- The reducer anchors are `moe_sum_reduce_kernel(` at line 72, `a0 *= scale;`
  at line 117, and `__float2bfloat16_rn` at line 123 — fp32 accumulation,
  scale after the sum, one final cast.
- Recorded deployment evidence contains the expected `libmctlassEx.so`,
  `mctlassEx.h`, `FusedMoeGEMM.py`, and `MaskedGroupedGEMMCombine.py` hashes and
  the `GemmMaskedGroupedCombine`/`c600u` combine symbols.

Evidence hashes (sha256):

```text
8008fceeed43f4b5267b7a6788bf6f75766224e7eed95ecfb76fd96bc2599e20  docs/evidence/verify_gate0_local_20261214.json
fe129977c505013b34d21fe05a799b405956bc8d6ce6179a4d8a563a3318d550  docs/evidence/verify_gate0_local_20261214.md
62f541984fbb789c508aae6c46634f5cb5693b39b32d21505254c82cfc3168df  docs/evidence/wiki_queries_20261214.md
3c12706fca557a5415fb926dc105a3c16abeea56043849beef6afa1116517b5b  tools/gate0_citations.json
99e08ab94422de1db43df78eb42218bf8c17bb5426f14ae88a5f346de33d3670  tools/verify_gate0_evidence.py
895c186d5dc29dafb302414bbbf941081f77e9f1fc6824562deac099e5889504  tools/test_verify_gate0_evidence.py
```

Wiki evidence: pinned commit
`738a12684143734c19ebe749b4ee0990f82470ff`; strict int8 and bf16 MoE queries
returned exit 3 and are recorded as a stop; non-strict pages
`api-mctlass-ex-fused-moe`, `api-mctlass-epilogue`,
`technique-epilogue-fusion`, `kernel-moe` are recorded as leads, with the
SDK-3.8.2.6 caveat and no claim that they prove the deployment wheel.

Decision: AC-1/AC-1.1/AC-2 implemented; no GPU, service, vendor contact,
candidate, or benchmark action. Proceed to the next round for AC-3.

## RLCR Round 1 — full Gate 1A package (AC-1..AC-8)

### P-101 — Phase 0 repair of the AC-1/AC-1.1 baseline

Commands/results:

```text
python3 -m unittest tools/test_verify_gate0_evidence.py -v
  -> Ran 14 tests ... OK (real spec, flipped hash, missing anchor,
     out-of-range, missing file, combined hash+anchor (no traceback),
     recorded-artifact mismatch, recorded-evidence mismatch, provenance
     mismatch, missing staged diff, missing initial state, missing
     dist-info, CLI overrides, AST import walk)
python3 tools/verify_gate0_evidence.py --spec tools/gate0_citations.json \
  --json-out docs/evidence/verify_gate0_local_20261214.json \
  --md-out docs/evidence/verify_gate0_local_20261214.md
  -> overall PASS, exit 0; 9 source rows, 12 recorded artifacts,
     3 recorded evidence rows, 6 provenance facts
```

The manifest now records per-row reproduction commands, repo/task HEAD
commits, expected lines, the match/mismatch/unverifiable status enum, the
staged two-line `kernel_key` diff, the initial-tree absence facts (bench/
baseline/solution/tools and docs at the base commit), and the mcoplib
dist-info check. The combined hash+anchor fixture no longer tracebacks.

Wiki evidence now includes Q8 `get_page.py kernel-moe --summary` and the
first-page truncation note for Q3/Q4.

### P-102 — task3 golden oracle (AC-3)

```text
python3 tools/generate_golden_vectors.py
  -> 11 vectors, content_sha256 bc1274126ce56906004a4aa66ad37be9a7ee6fd641da8e6ef7d82eb80e9912e5
python3 -m unittest tools/test_golden_oracle.py -v
  -> Ran 20 tests ... OK (all 65,536 bf16 patterns, all bf16 midpoints,
     10,000 random float32, specials, exact/fast, contracts A/B,
     sentinel rows, route order, strided buffers, nonzero-out rejection,
     frozen-vector hashes and recomputation)
```

Key frozen results: `fast_vs_exact_rounding_exact` = `0x4110`,
`fast_vs_exact_rounding_fast` = `0x4111`; `overflow_to_inf` = `0x7f80`;
`subnormal` = `0x0002`. The oracle is a contract reference only; its
non-claims are in `docs/golden_oracle.md`.

### P-103 — task5 workload manifest (AC-4)

```text
python3 tools/generate_workloads.py
  -> 39 rows, 36 unique M; production M=176/2539/8368/16384; grid 35 rows
python3 tools/validate_workloads.py --json-out docs/evidence/workloads_validation_20261214.json
  -> overall PASS, exit 0
python3 -m unittest tools/test_validate_workloads.py -v
  -> Ran 10 tests ... OK
```

`config.toml` now points `shape_source_json` and `workloads_json` to
`bench/workloads.json`. The 35-shape source is the mhc_pre
`scripts/official_api_compare.py` (sha256 `0f97225b...`, lines 72-75); the
validation JSON is `runs/run_f02/validate_full.json` (sha256 `df9b40bb...`).

### P-104 — task6 six-axis classifier (AC-5)

```text
python3 -m unittest tools/test_classify_vendor_surface.py -v
  -> Ran 8 tests ... OK (current -> SURFACE_INCOMPLETE with ten reasons
     across four failing axes;
     synthetic C550 -> GO_PENDING_REPRO; incomplete -> INSUFFICIENT_EVIDENCE;
     strings-only -> INSUFFICIENT_EVIDENCE/UNKNOWN; stale wheel -> NO_GO;
     no vendor/network imports; re-entry checklist present)
```

Fixtures: `tools/fixtures/vendor_surface_{current,synthetic_c550,incomplete,
strings_only,stale_wheel}.json`. Re-entry commands:
`docs/reentry_checklist.md`.

### P-105 — task8 Gate 2 specification (AC-7)

Created `docs/gate2_harness_spec.md`: Arm A (deployed FusedMoeGEMM +
moe_sum_reduce) versus Arm B (vendor combine, no reduce), the correctness
matrix, the dispatch/fallback matrix, the performance model, the
operator-chain gate (38 -> 0 calls, >=0.9 % at M=2539, no shape >1 %
regression), the Gate 3 e2e gate (>=0.5 % over A/A noise), and the statement
that 1.2x is impossible given the 1.17 % prize.

Corrected the staging arithmetic in `docs/gap0.md` and the vendor request:
full fp32 top-k staging is `M*topk*N*4` = 21.6 / 312.0 / 1,028.3 / 2,013.3 MB
at M = 176/2539/8368/16384. The canonical Gate 2 template is
`/home/tk/work_new/data/KDA-Pilot/llm/docs/standalone_metax_benchmark_template.py`
sha256 `887c31e6...`; the helper hashes are README `61c963bb...`,
metax_gate `26528ee4...`, summarize `6fdb1095...`. These files are absent
from this worktree and are a Gate 2 prerequisite.

### P-106 — task9 audit, artifacts, vendor request, handoff, consistency (AC-6, AC-8)

```text
python3 -m unittest tools/test_audit_no_gpu.py -v  -> Ran 4 tests ... OK
python3 tools/audit_no_gpu.py --json-out docs/evidence/no_gpu_audit_20261214.json
  -> PASS, attempted_count 0, quoted_count 16
python3 tools/build_artifact_manifest.py
  -> docs/evidence/artifact_manifest_20261214.json (43 files at first build)
python3 tools/check_consistency.py --json-out docs/evidence/consistency_check_20261214.json
  -> PASS
python3 -m unittest tools/test_check_consistency.py -v  -> Ran 10 tests ... OK
```

Updates: `docs/vendor_request...` now states BLOCKED-VENDOR, adds the oracle
formula, contract A/B, zero-init/sentinel/order requirements, the wheel
re-check list, the six-axis classifier, the ABI/dataflow list, the
reject-launch-fused-materialization rule, and the C7 boundary.
`docs/handoff.md` and `docs/gap0.md` state BLOCKED-VENDOR with the
missing-axis table, evidence list, coordinator action, and the exact
"no usable C550/xcore1000 per-channel int8xint4 combine surface is currently
available" wording. `docs/gap0.md` also corrects the 35-shape citation.

### P-107 — Codex audits launched

```text
task4 independent reducer/combine audit:
  ask-codex.sh --codex-model deepseek-v41-flash-1017:max --codex-timeout 3600
  log .humanize/kernel-agent/codex_oracle_audit.log (completed; see P-108)
task7 adversarial classifier/dispatch audit:
  ask-codex.sh --codex-model deepseek-v41-flash-1017:max --codex-timeout 3600
  log .humanize/kernel-agent/codex_classifier_audit.log (completed; see P-108)
```

No GPU, service, vendor contact, candidate, or benchmark action.

### P-108 — independent audits integrated

Codex oracle contract audit (task4): exit 0, duration 781 s, raw log
`.humanize/kernel-agent/codex_oracle_audit.log`
sha256 `ad3c9b3043018a1a0b745bcb297d41ebe016c6140ddc67014b2b160de596769e`.
Verdict ISSUES. Integrations:

- contract B now rejects every mode other than `fast` and rejects non-bf16
  contributions; `_weight_is_one` checks length;
- deterministic fast-staged (oracle) separated from order-nondeterministic
  fast-atomic (ULP-only, never bitwise); `combine_fast_with_order` added;
- `deployed_reducer_contiguous` models the overwrite/all-slots reducer;
  `combine_sorted_rows` models the candidate sentinel skip; accumulate mode
  requires zero-init;
- route completeness/uniqueness enforced; flattened `topk_weights` supported
  in the token-major and sorted-row APIs;
- mutation tests expanded (unknown mode, wrong length, non-bf16, duplicate k,
  missing k, nonzero sentinel, fast order, max-finite ULP); 29 oracle tests;
- citations corrected (`BF16Vec8` `:55-67`, kernel `:70-134`, scale `:117-118`,
  casts `:123-130`, one cast per element); fusion-flag hazard documented;
- provenance corrected: pinned `a5817cbe` + recorded two-line patch
  reconstructs `528dd238...`; the shared worktree moved to `15ec9fce`
  (drift recorded, not used as the deployment snapshot).

Codex classifier/dispatch audit (task7): exit 0, duration 785 s, raw log
`.humanize/kernel-agent/codex_classifier_audit.log`
sha256 `f36295db1359a0890b9ec46c94d9e6c0fff0d60eb9bc3ec1dfebe3fef7aafd7d`.
Verdict ISSUES. Integrations:

- strict typed schema (JSON booleans, integer counts, 64-hex hashes,
  non-empty string lists); null/wrong-typed/empty required values -> UNKNOWN;
- independent `--expected-wheel-sha256` pin (the record's own expected hash is
  advisory); header/wrapper/fatbin pins are required for a GO;
- arch requires xcore1000/c550 and a strict `Mck_*combine*` kernel; header
  symbols and `no_combine` rejected; fatbin hash/source/evidence required;
- routing contradiction -> UNKNOWN; topk=6 and the full standard routing
  required; reachability requires a non-boolean count, commit, and call path;
- ABI/API require header/wrapper hashes and a combine pybind export; exit
  status is 0 only for `GO_PENDING_REPRO` and 2 for every other verdict;
- 17 classifier tests including all-false strings, scalar/empty/unknown arch,
  contradictory routing, boolean reachability, negative/string header counts,
  null fields, self-attested stale wheels, and all reasons across the four
  failing axes;
- Gate 2 dispatch rows added for fast/contract-B selection,
  `mul_routed_weight`, `apply_router_weight_on_input`, A-scale layout,
  `topk_weights`/id dtype, routed scaling, shape set, workspace, and
  header/wrapper/fatbin skew.

Audit evidence docs: `docs/evidence/oracle_contract_audit.md`,
`docs/evidence/classifier_dispatch_audit.md`.

### P-109 — shared metax_sglang drift during Gate 1A

While running the full suite, the shared `/home/tk/work_new/metax_sglang`
checkout moved from `a5817cbe` to `15ec9fce` (clean) under this task. The
deployment evidence was not invalidated: at pinned `a5817cbe` the seven
non-kernel files hash to the recorded deployment values, and
`fused_moe_triton_kernels.py` pinned blob `e10aa7a4...` plus the recorded
two-line `kernel_key` patch reconstructs `528dd238...`. The verifier now
records pinned blob, reconstructed hash, current-worktree hash, and the drift
separately. The shared tree is not task-owned and was not modified.

### P-110 — final Gate 1A checks

```text
python3 -m unittest discover -s tools -p 'test_*.py'
  -> Ran 100 tests ... OK
python3 tools/verify_gate0_evidence.py ...  -> overall PASS, exit 0
python3 tools/validate_workloads.py ...     -> PASS (document arithmetic checked)
python3 tools/audit_no_gpu.py ...           -> PASS, attempted 0, quoted 5,
                                               statement 7, historical 5
python3 tools/build_artifact_manifest.py    -> 48 files + 4 raw Codex logs
python3 tools/check_consistency.py ...      -> PASS
```

No GPU, service, vendor contact, candidate, or benchmark action.

### P-111 — final adversarial audit integrated (task10)

Codex final audit: exit 0, duration 1861 s, raw log
`.humanize/kernel-agent/codex_final_audit.log`
sha256 `891d1ed2dcb74286534fdf973379556fa81959f770d2fdb7eea43db40d36e04b`.
Verdict ISSUES; every REQUIRED_FIXES item was integrated (details and the
per-item resolution table are in
`docs/evidence/final_blocked_vendor_audit.md`):

- regenerated the artifact manifest after all edits; it now also hashes the
  cited raw Codex audit logs in a separate `cited_audit_logs` section and
  states its exact scope (tracked package files; excludes itself and
  `.humanize/` round state);
- qualified the `probe_summary_49477_20261214.md` SGLang identity with the
  pinned `a5817cbe` snapshot, the `e10aa7a4...` blob plus recorded two-line
  patch reconstructing `528dd238...`, and the `15ec9fce` shared-tree drift;
  fixed the `gap0.md` comparison-table shorthand;
- labeled `status_resume_20261214.md` historical W1/W2a context (reported, not
  verified); `audit_no_gpu.py` schema v2 classifies document hits as
  quotation, statement, or historical and fails only on attempted actions;
- labeled the 432.1 ms / 5,042.9 us / 1.17 % / 132.7 us / 1,372 GB/s / 101 %
  numbers reported external, unverified, with no raw trace packaged, across
  gap0, handoff, vendor request, workloads, and the plan; the workload
  manifest and validator enforce the wording;
- corrected the M=8,368 doc traffic to 599,818,240 B / 599.818 MB and made the
  validator recompute the document table from `M*7*5120*2`;
- classifier: missing repro -> INSUFFICIENT_EVIDENCE; required independent
  header/wrapper/fatbin pins; whole-token layout matching; identifier-shaped
  combine exports; synthetic provenance rejected except under the explicit
  test-only `--allow-test-fixtures` flag;
- graph capture split into exact/fast-staged bitwise and fast-atomic measured
  ULP-distribution rules across gate2 spec, plan, gap0, and dispatch matrix;
- oracle rejects unknown contracts, requires `out` for `accumulate=True`,
  requires exact flattened `topk_weights` length, and rejects non-unit
  contract-A weights at the wrappers (6 new tests);
- removed the stale plan §11.4 serving-shape citation, labeled the vendor
  contract A equation and added contract B, normalized fast-staged/fast-atomic
  terminology, and scoped "combine API exists" to C600U/blockwise;
- resolved the stale pending markers in the audit-launch log entries and added
  `docs/process.md` to
  the consistency checker (with a documented placeholder-quoting exemption).

Final checks after integration: 100 tests OK; verifier PASS; workload
validator PASS; no-GPU audit PASS (attempted 0); consistency PASS.

### P-112 — coordinator opened C500 10.201.6.8; CPU lane continued

At 2026-12-14 17:30 the coordinator opened the shared C500 host `10.201.6.8`
/ container `kezengxiang_sglang` (8×C500, MACA 3.10.1.11, sglang 0.5.19) and
pointed this task at `/home/tk/work_new/data/kda-pilot-launch/gpu_access_10.201.6.8.md`
(read read-only). That document's §5 states for this task: Gate 1A remains
BLOCKED-VENDOR; the 0.5.19/MACA 3.10.1.11 evidence is NON-DEPLOY contrast
only, not usable for go/no-go, and the host does not change the verdict
unless the vendor supplies a C500/C550 per-channel combine.

Decision: no GPU action was taken and none is runnable for this task. Gate 0
already recorded that the 10.201.6.8 surface (MACA 3.10.1.11) has **no**
`MaskedGroupedGEMMCombine` / combine API at all, so there is no candidate to
smoke-test, and any benchmark there would be C500/NON-DEPLOY evidence that
cannot support the C550 deployment verdict. Staging a task copy or occupying
a C500 would add scope and risk without advancing Gate 1A or Gate 2. The CPU
lane was continued: the final adversarial audit was integrated and the
CPU-only checks were rerun. Gate 2 still requires a vendor wheel with a
C550/xcore1000 per-channel combine and a coordinator-assigned slot on the
deployment-class hardware. No GPU command, service action, staging, or vendor
contact was performed.

### P-113 — Round 1 review corrections

The Round 1 review reproduced five blocking gaps (BSI-1..BSI-5). Fixes and
verification:

- BSI-1: `tools/verify_gate0_evidence.py` now fails with `worktree_missing`
  and exit 3 when a cited source worktree file is absent. The
  `allow_missing_worktree` escape requires a non-empty
  `worktree_missing_reason`; a missing reason is
  `worktree_missing_reason_missing`, also exit 3. Tests use a temp git repo:
  `test_missing_worktree_file_fails_even_when_pinned_blob_reconstructs`,
  `test_missing_worktree_file_can_be_allowed_with_a_recorded_reason`, and
  `test_allow_missing_worktree_without_reason_fails`.
- BSI-2: `render_markdown()` now renders per-source expected worktree/pinned
  hashes, actual pinned/worktree hashes, reproduction commands, and a
  worktree-missing exception list; recorded artifacts now show `path` and
  `reproduction_command`. `test_markdown_records_commands_paths_and_expected_hashes`
  asserts every row's command and expected hashes plus `Overall: **PASS**`.
- BSI-3 (this entry): the manifest provenance chain is:
  - R1 manifest `afb352f1481c3f3402fc9b3757c7569d38760720442986ac3d1603bca589dad1`
    at `2d613d7` (generation HEAD `2113cf8`);
  - committed R2 intermediate `f06420c7ba9005fd77ededfe4008efcd5d490115a0267c79924047aaa8313224`
    at `d774cb4` (generation HEAD `ebf0cfa`);
  - committed R2 final `742ccd1755b62bcf985862ee703d62c7f494c423cbf931a7d055cbc48dcfca9b`
    at `4f5cd24` (generation HEAD `d774cb4`);
  - committed pre-refresh intermediate
    `ef12e3c50524e61cf8f87355534af44e5596f218d57b6dcc52d230a8c939158f`
    at `031725d` (generation HEAD `d013840`);
  - committed pre-stable intermediate
    `b263d90ea769dc4ab39faf9a507d1f74e5ce788d2ac56997142b515b93102a64`
    at `0f7eb79` (generation HEAD `bbde24a`, 49 files); it remained the
    manifest in `9a0ec49`'s tree, and the stable aggregate below was
    generated after `9a0ec49`;
  - uncommitted transients that are not package artifacts:
    `3ed7de2e8d186d4c0eeb3f0861d65b705932582cc249b954ec68167734efdddb`
    (HEAD `4dbb971`) and `727a8f9ae0efb8bf3db771da5c1af5cbfe5aa1f68bbc5ff126e2986908a6f0ef`
    (an uncommitted rebuild at HEAD `0f7eb79`, superseded by `b263d90e...`);
  - final self-reference-safe aggregate
    `48e161d2955d9cc9ef44840ef53069f8ddefaca62ae948466a99b700f40329ee`;
    its generation HEAD is `9a0ec49` and it is first committed in
    `6710f44`. Refreshed manifests with the same aggregate: generation HEAD
    `bd1f93d` committed in `9fa7d51`, and generation HEAD `c44dced`
    committed in `a60cc80`; every refresh keeps the aggregate because the
    process log and volatile generation fields are excluded.
  The aggregate excludes `generated_at`, `content_sha256`, `current_head`,
  `worktree_status`, and the `docs/process.md` entry in `files`
  (`content_sha256_note`); every file, including `docs/process.md`, remains
  individually hashed. This lets this entry record the final aggregate
  without changing it. The one-commit lag is stated in `current_head_note`.
- BSI-4: `docs/gate2_harness_spec.md` has the route-permutation correctness
  row; `test_route_row_permutation_is_invariant` uses a cancellation vector
  and a negative control; `docs/golden_oracle.md` states the coverage.
- BSI-5: `docs/vendor_request_moe_down_gemm_epilogue.md` §5.3 is
  mode-specific (exact contract A `max_abs_diff == 0` and mismatch 0;
  fast-staged same-bf16-`C` 0 ULP with an fp32-`C` measured band plus
  graph-replay stability; fast-atomic measured ULP distribution, never
  bitwise); §6 says "reported external 1.17 %, unverified". The consistency
  checker requires the mode strings and rejects the stale blanket sentence
  and unqualified `(measured` text, with negative fixtures. (The Round 12
  correction replaced the earlier one-ULP wording; see P-122.)
- Queued hardening: `combine_sorted_rows` infers a uniform contiguous topk
  for contract A with weights and raises `ContractError` when ambiguous; the
  classifier audit records the exact test-only current-fixture recipe; the
  consistency checker uses clause-level negation and scans the three evidence
  audit docs; the no-GPU audit records its excluded metadata files and scope
  note.

Commands and results:

```text
python3 -m unittest discover -s tools -p 'test_*.py'
  -> Ran 118 tests ... OK
python3 tools/verify_gate0_evidence.py --task-root . --spec tools/gate0_citations.json \
  --json-out docs/evidence/verify_gate0_local_20261214.json \
  --md-out docs/evidence/verify_gate0_local_20261214.md
  -> overall PASS, exit 0
python3 tools/validate_workloads.py --json-out docs/evidence/workloads_validation_20261214.json
  -> PASS
python3 tools/audit_no_gpu.py --root . --json-out docs/evidence/no_gpu_audit_20261214.json
  -> PASS, attempted 0
python3 tools/check_consistency.py --root . --json-out docs/evidence/consistency_check_20261214.json
  -> PASS
python3 tools/build_artifact_manifest.py
  -> wrote docs/evidence/artifact_manifest_20261214.json: 49 files; cited_audit_logs: 4
```

Regenerated evidence hashes (Round 3 final; the workload and consistency
values are unchanged from Round 2):

```text
7912d130ddae280b7128e0c6324978c13a77a088d43c07902109f63f6804c573  docs/evidence/verify_gate0_local_20261214.json
ae6e02813ab7685e766d871a3e1e046e00fcd19d5c67d2a5eb298021314d222b  docs/evidence/verify_gate0_local_20261214.md
103b1a1e4768d44a9a540d65c66fef0979bbd4e292911a4865818c1d06ce5453  docs/evidence/workloads_validation_20261214.json
38c50d544d2e453953e50c6295828907934ad84a394ebbb498bf2eb16f3e66ab  docs/evidence/no_gpu_audit_20261214.json
a01b04d6057e1f95943ee08e47de6bfdd65ed4583541d33b529cf5f5f1d5a7e1  docs/evidence/consistency_check_20261214.json
```

No GPU command, service action, vendor contact, kernel candidate, or
benchmark was performed. The terminal state remains BLOCKED-VENDOR.

### P-114 — Round 3 review corrections

The Round 3 review found AC-6 documentation gaps in P-113, not a manifest
mechanism failure. Corrections:

- P-113's build output is corrected to `49 files; cited_audit_logs: 4`; the
  historical P-110 entry keeps its Round-2 48-file count.
- P-113's chain now records the committed pre-stable intermediate
  `b263d90e...` at `0f7eb79` (generation HEAD `bbde24a`, 49 files), labels
  `727a8f9a...` as an uncommitted rebuild at that HEAD superseded by
  `b263d90e...`, and records both stable-scheme refreshes
  (`bd1f93d -> 9fa7d51`, `c44dced -> a60cc80`).
- Round 3 queued fixes and tests:
  - the no-GPU audit derives its scope note from the actual tree, records
    `excluded_metadata_present/absent` (including `launch.sh`), and
    `test_real_run_has_no_attempted_actions` asserts it;
  - the consistency checker splits comma/`but`/`however`/`yet` clauses and
    `test_comma_clause_negation_does_not_mask_a_false_claim` asserts the
    rejection;
  - verifier console errors include the mismatched file path, asserted by
    `test_flipped_hash_fails_with_named_entry`;
  - the `initial_tree` provenance row carries `snapshot_note`, separating the
    verification-time HEAD/worktree from the Gate-1A initial tree.
- Refresh chain, all carrying aggregate `48e161d2...`:
  `0b21649 -> fd90a59`, `bd1f93d -> 9fa7d51`, `c44dced -> a60cc80`
  (left side is the generation HEAD, right side the manifest commit).

Final checks: 118 tests OK; verifier PASS; workload validator PASS; no-GPU
audit PASS with zero attempted actions; consistency PASS. Manifest
verification: 49 file hashes and four raw Codex-log hashes match; the
`docs/process.md` entry equals the committed bytes; recomputing the aggregate
from the committed manifest yields `48e161d2...`.

Rule: aggregate `48e161d2...` excludes the process log and the volatile
generation fields (`generated_at`, `content_sha256`, `current_head`,
`worktree_status`). The first manifest commit with that aggregate is
`6710f44`; every later manifest refresh after P-114 keeps the same aggregate
and does not need a new process entry. The process log and this refreshed
manifest are committed in the closeout, with the manifest hashing the
committed process bytes.

No GPU command, service action, vendor contact, kernel candidate, or
benchmark was performed. The terminal state remains BLOCKED-VENDOR.

### P-115 — Round 5 review fixes

Three code-review findings were fixed:

- Validator robustness: `tools/validate_workloads.py` now checks the external
  grid source before hashing. A missing source is a structured
  `grid source missing` error with exit 2, not a raw traceback; the hash
  comparison is skipped. The validator also accepts `--validation-json` and
  uses that path for the provenance hash, matching the generator's option.
  Tests: `test_missing_grid_source_fails_with_a_structured_error` and
  `test_custom_validation_json_is_used_for_the_hash_check`.
- Handoff: the stale "Next gate: Gate 1A" row is replaced by a Gate 2 row
  that states the vendor C550/xcore1000 per-channel combine and
  coordinator-assigned slot preconditions; the Gate 1A complete row comes
  first.
- Workload doc: "four external scalar `fixed.measured_*`" is corrected to
  three scalar values plus the descriptive `fixed.measurement_provenance`
  string.

The artifact bytes changed (validator, its tests, handoff, workload doc), so
the manifest aggregate moved from `48e161d2...` to
`a03ecd62cc2fc2d290167ae5250a9bb1fbccac7df08a82bde1fe4e630a1ca361`. Its
generation HEAD is `d96cea6` and it is first committed in `e599197`; a
refreshed manifest after this entry keeps the same aggregate because the
process log and volatile generation fields are excluded.

Checks: 120 tests OK; verifier PASS; workload validator PASS; no-GPU audit
PASS with zero attempted actions; consistency PASS.

No GPU command, service action, vendor contact, kernel candidate, or
benchmark was performed. The terminal state remains BLOCKED-VENDOR.

### P-116 — Round 6 review fixes

Three code-review findings were fixed:

- Contract-B wrappers: `combine_token_major` and `combine_sorted_rows` now
  forward the caller's `mode` to `combine_contract_b` instead of hard-coding
  `fast`, so `contract="B"` with `exact` or an unknown mode raises
  `ContractError`. Tests: `test_token_major_contract_b_rejects_non_fast_modes`
  and `test_sorted_rows_contract_b_rejects_non_fast_modes`; valid fast-mode
  contract-B paths keep passing.
- Workload-validation evidence: regenerated
  `docs/evidence/workloads_validation_20261214.json` with
  `python3 tools/validate_workloads.py --json-out ...`. It now records the
  committed `docs/workloads.md` hash `c2d972f6...` and the workload manifest
  hash `51ddb90f...`; the validator result is PASS.
- Validator schema robustness: rows are checked for an integer positive `m`
  before any `sorted()`/`set()` use, and overlap entries require an integer
  `m`, so a manifest with `"176"`, `null`, or boolean M reports
  `m must be a positive integer` with exit 2 instead of a traceback. Test:
  `test_non_integer_m_fails_with_a_structured_error`.

Checks: 123 tests OK; verifier PASS; workload validator PASS; no-GPU audit
PASS with zero attempted actions; consistency PASS.

The artifact bytes changed (oracle, its tests, validator, its tests, workload
evidence), so the stable manifest aggregate moved from `a03ecd62...` to
`af53561b5648ef415d78ba2a2cbce6dec00f9f1b1910e6e9e4a641df552db1e5`. Its
generation HEAD is `b466916` and it is first committed in `953cdb3`; a
refreshed manifest after this entry keeps the same aggregate because the
process log and volatile generation fields are excluded.

No GPU command, service action, vendor contact, kernel candidate, or
benchmark was performed. The terminal state remains BLOCKED-VENDOR.

### P-117 — Round 7 review fix (self-contained workload provenance)

The Round 7 review found that the workload tools defaulted to absolute paths
in a different timestamped sibling worktree, so validation was not
reproducible off this host. Fix:

- Vendored `bench/provenance/official_api_compare_shapes.txt` (the exact
  35-value `--shapes` excerpt; sha256
  `dc4a3e450e17282cbaef56896924b73499ccb49b048eb60aa133d51fdc36400c`) and
  `bench/provenance/validate_full.json` (sha256
  `df9b40bb8f4fd956ecccb3e1a97e667bfc07475e7ba6d1a79a437f7d8f7903e4`).
- `tools/generate_workloads.py` and `tools/validate_workloads.py` now
  default to the repo-relative vendored files. The manifest provenance stores
  `bench/provenance/...` paths and hashes, plus the upstream source hash
  `0f97225b...` as lineage only; the validator rejects absolute provenance
  paths and checks both upstream hashes.
- `bench/workloads.json` was regenerated; the validator passes from the task
  root without `--grid-source`/`--validation-json`, and
  `test_default_provenance_is_repo_relative_and_vendored` asserts the
  portability contract.
- `docs/workloads.md` now names the vendored paths and the upstream lineage;
  the manifest builder also hashes `bench/**/*.txt`.

The workload-validation evidence was regenerated: it records workload
manifest `70177b97...`, workload doc `da705a6c...`, validation JSON
`df9b40bb...`, and PASS. Checks: 124 tests OK; verifier PASS; no-GPU audit
PASS with zero attempted actions; consistency PASS.

The artifact bytes changed (vendored provenance, generator, validator, tests,
workload doc, evidence, builder), so the stable manifest aggregate moved from
`af53561b...` to
`d6b9e511edbbdecfaa3af51df9fc8e9a92a3c34eb6ebc6e4f6278cb75176965b`
(51 files because the two vendored provenance files are hashed). Its
generation HEAD is `90712b4` and it is first committed in `e56f314`; a
refreshed manifest after this entry keeps the same aggregate because the
process log and volatile generation fields are excluded.

No GPU command, service action, vendor contact, kernel candidate, or
benchmark was performed. The terminal state remains BLOCKED-VENDOR.

### P-118 — Round 8 review fix (Gate 0 evidence refresh)

The Round 8 review found that the dated Gate 0 verifier evidence still
recorded the pre-Round-5 `docs/handoff.md` hash. Re-ran:

```text
python3 tools/verify_gate0_evidence.py --task-root . --spec tools/gate0_citations.json \
  --json-out docs/evidence/verify_gate0_local_20261214.json \
  --md-out docs/evidence/verify_gate0_local_20261214.md
  -> overall PASS, exit 0
```

The refreshed evidence records `recorded_evidence[handoff_status].sha256 =
a9dd5144...`, equal to the committed `docs/handoff.md`; the Gate 0
reproduction and recorded-artifact statuses are unchanged. Refreshed file
hashes:

```text
a4e496a16b568a339211002fae35fbd1be9e8aa06c7fba65f922ed8f4e3e6004  docs/evidence/verify_gate0_local_20261214.json
e8160b77d3f1d7b19001e2bf3a17c6bc1a8e727d599a51adaf37cc46e309404a  docs/evidence/verify_gate0_local_20261214.md
```

Checks: 124 tests OK; verifier PASS; workload validator PASS; no-GPU audit
PASS with zero attempted actions; consistency PASS.

The evidence bytes changed, so the stable manifest aggregate moved from
`d6b9e511...` to
`8fc1e3c63c92f255380898b8b44c14d59bd74722f8cc7b77d42b4011c9f4b55c`. Its
generation HEAD is `16d8964` and it is first committed in `048a268`; a
refreshed manifest after this entry keeps the same aggregate because the
process log and volatile generation fields are excluded.

No GPU command, service action, vendor contact, kernel candidate, or
benchmark was performed. The terminal state remains BLOCKED-VENDOR.

### P-119 — Round 9 review fixes

Two P3 findings were fixed:

- Classifier evidence wording: `docs/evidence/classifier_dispatch_audit.md`
  and the historical process entries now say the current fixture is
  `SURFACE_INCOMPLETE` with all reasons across the four failing axes (ten
  entries today), not "five reasons".
  `test_current_deployment_is_surface_incomplete` asserts
  `len(result["reasons"]) == 10`, so the count cannot drift silently.
- Validator cwd independence: `DEFAULT_CONFIG`, `DEFAULT_DOC`, and the
  `--workloads` default are now anchored to
  `Path(__file__).resolve().parent.parent`, like the vendored provenance
  defaults. `test_validator_works_from_an_outside_working_directory` runs the
  validator from a temporary cwd and gets PASS.

Checks: 125 tests OK; verifier PASS; workload validator PASS; no-GPU audit
PASS with zero attempted actions; consistency PASS.

The artifact bytes changed (classifier audit, validator, tests), so the stable
manifest aggregate moved from `8fc1e3c6...` to
`2fcd8e0e214f51dfa0238b215ba75c3baa5af83ad3e0d2ca101439c2dffaf0d1`. Its
generation HEAD is `aac53fa` and it is first committed in `33039d0`; a
refreshed manifest after this entry keeps the same aggregate because the
process log and volatile generation fields are excluded.

No GPU command, service action, vendor contact, kernel candidate, or
benchmark was performed. The terminal state remains BLOCKED-VENDOR.

### P-120 — Round 10 review fix (generator output default)

The Round 10 review found that `tools/generate_workloads.py` anchored the
grid-source and validation-JSON defaults to the task root but left the
`--output` default CWD-relative, so running from another directory wrote a
stray manifest. Fix:

- Added `DEFAULT_OUTPUT = TASK_ROOT / "bench" / "workloads.json"` and used it
  as the `--output` default.
- Added `tools/test_generate_workloads.py`:
  `test_default_output_is_task_root_anchored` asserts the absolute
  task-root path; `test_outside_cwd_run_reproduces_the_frozen_manifest` runs
  the generator from a temporary cwd with an explicit output and verifies the
  bytes equal the frozen manifest with no stray `bench/workloads.json`.

Checks: 127 tests OK; verifier PASS; workload validator PASS; no-GPU audit
PASS with zero attempted actions; consistency PASS.

The artifact bytes changed (generator, new test), so the stable manifest
aggregate moved from `2fcd8e0e...` to
`3d15c8812bbe240583e1a2c9ce9982b7159959b1ade970f12b5491ed0a8eb078`
(52 files because the new test is hashed). Its generation HEAD is `6121de1`
and it is first committed in `31c5348`; a refreshed manifest after this entry
keeps the same aggregate because the process log and volatile generation
fields are excluded.

No GPU command, service action, vendor contact, kernel candidate, or
benchmark was performed. The terminal state remains BLOCKED-VENDOR.

### P-121 — Round 11 review fix (classifier repro typing and 1-D layouts)

The Round 11 review found two fail-open/false-fail issues in
`tools/classify_vendor_surface.py`:

- `repro_present = bool(repro.get("standalone_repro_path"))` accepted a
  wrong-typed JSON value (`true`, `1`, `["x"]`, `{...}`) as a recorded repro
  path and could return `GO_PENDING_REPRO` with exit 0.
- A redundant substring pre-check (`"per_token"` or `"1d"` in the lowercased
  layout) ran in addition to the documented whole-token layout matcher and
  false-FAILed `per-token`, `per token`, and `1-D` layouts with
  `SURFACE_INCOMPLETE`.

Fix committed as `3e20965`:

- `repro_present` is now `is_string(repro.get("standalone_repro_path"))`, so
  only a non-empty string counts; a missing, null, wrong-typed, or empty path
  is `INSUFFICIENT_EVIDENCE` with `repro.standalone_repro_path` in
  `missing_evidence` and exit 2.
- The redundant pre-check is deleted; `is_combine_layout` is the single
  decision point. It now also accepts the documented `1-D` spelling
  (tokens `["1", "d"]`) while its negation guard still rejects `not_1d` and
  `not_1-D`.
- `tools/test_classify_vendor_surface.py` gained
  `test_wrong_typed_repro_path_fails_closed` (values `True`, `1`, `["x"]`,
  `{"path": "x"}`, `""`) and `test_positive_1d_scale_layout_spellings_pass`
  (`per-token`, `per token`, `1-D`, `1d`, `per_token_1d`); the negated-layout
  test now also covers `not_1-D`.
- `docs/reentry_checklist.md` and `docs/evidence/classifier_dispatch_audit.md`
  now state that a missing, null, or wrong-typed repro path is insufficient
  evidence.

Checks (CPU only):

```text
python3 -m unittest discover -s tools -p 'test_*.py'
  -> Ran 129 tests ... OK
python3 tools/verify_gate0_evidence.py --task-root . --spec tools/gate0_citations.json \
  --json-out docs/evidence/verify_gate0_local_20261214.json \
  --md-out docs/evidence/verify_gate0_local_20261214.md
  -> overall PASS, exit 0
python3 tools/validate_workloads.py --json-out docs/evidence/workloads_validation_20261214.json
  -> PASS
python3 tools/audit_no_gpu.py --root . --json-out docs/evidence/no_gpu_audit_20261214.json
  -> PASS, attempted 0
python3 tools/check_consistency.py --root . --json-out docs/evidence/consistency_check_20261214.json
  -> PASS
```

The artifact bytes changed (classifier, tests, two docs, refreshed evidence),
so the stable manifest aggregate moved from `3d15c881...` to
`dc7c55b7ad3f4bef160c98f0abc72e20223e848173946abfa4c3884ed6bdadb9`
(52 files). Its generation HEAD is `5475316` and it is first committed in
`bd8a0e2`; a refreshed manifest after this entry keeps the same aggregate
because the process log and volatile generation fields are excluded.

No GPU command, service action, vendor contact, kernel candidate, or
benchmark was performed. The terminal state remains BLOCKED-VENDOR.

### P-122 — Round 12 review fixes (ULP criterion, audit scope, dtype checks, test portability, config note)

The Round 12 review found five accuracy/coverage defects:

- The fast-mode "at most one bf16 ULP" claim is false when a candidate keeps
  an fp32 `C`: cancellation can amplify the skipped per-contribution bf16
  cast by orders of magnitude. The claim was corrected in
  `docs/golden_oracle.md`, `docs/gate2_harness_spec.md`, `docs/gap0.md`,
  `docs/vendor_request_moe_down_gemm_epilogue.md`, and
  `docs/plan_gate1_gate3.md`: it applies only when the fast path consumes the
  same bf16 `C` as exact (0 ULP; the skipped cast is a no-op); an fp32-`C` or
  contract-B path requires a declared measured band plus the model-QA gate,
  never a one-ULP pass criterion. A new oracle test
  (`test_fast_exact_cancellation_exceeds_one_ulp`, contributions
  `[1000.0, -999.0, 0, ...]`, scale 1.5: exact 0.0, fast 1.5) demonstrates
  the divergence. `tools/check_consistency.py` now requires the
  `same bf16` and `measured band` wording instead of the removed
  `at-most-one-ULP` token.
- `tools/audit_no_gpu.py` scanned a hardcoded document subset. It now scans
  every `docs/**/*.md` file (the historical status log stays a separate
  classification) and the scope note says so; a new test proves an added
  `docs/*.md` file is scanned by default, and the real-run test asserts the
  previously omitted probe summary, Gate 1/3 plan, and final vendor audit are
  included.
- `tools/validate_workloads.py` checked `topk/n/k/experts_local` per row but
  not the dtype contract. It now also requires `output_dtype=bf16`,
  `input_a_dtype=int8_per_token`, and `weight_b_dtype=int4_per_channel`; a
  new test corrupts each field and expects exit 2.
- `tools/test_verify_gate0_evidence.py`'s real-spec tests required the
  author's `/home/tk/work_new/...` checkouts. The 14 real-spec/CLI tests are
  now guarded by `skipUnless(REAL_CHECKOUTS_PRESENT, ...)`; the temp-repo and
  import tests still run everywhere.
- `config.toml` `[selection].note` said "W4A16 only" and quoted a bare
  "Measured 1.17%". It now states the Gate 0 surface
  (MaskedGroupedGEMMCombine arch3/C600U FP4/FP8-blockwise only; no
  xcore1000/C550 per-channel combine; BLOCKED-VENDOR) and labels 1.17% as
  reported external, unverified.

Checks (CPU only):

```text
python3 -m unittest discover -s tools -p 'test_*.py'
  -> Ran 132 tests ... OK
python3 tools/verify_gate0_evidence.py --task-root . --spec tools/gate0_citations.json \
  --json-out docs/evidence/verify_gate0_local_20261214.json \
  --md-out docs/evidence/verify_gate0_local_20261214.md
  -> overall PASS, exit 0
python3 tools/validate_workloads.py --json-out docs/evidence/workloads_validation_20261214.json
  -> PASS
python3 tools/audit_no_gpu.py --root . --json-out docs/evidence/no_gpu_audit_20261214.json
  -> PASS, attempted 0
python3 tools/check_consistency.py --root . --json-out docs/evidence/consistency_check_20261214.json
  -> PASS
```

The artifact bytes changed (oracle/plan/vendor/gate2 docs, audit and
validator tests, consistency checker, config, refreshed evidence), so the
stable manifest aggregate moved from `dc7c55b7...` to
`b71e6154fdcfa231ba9af3d2d3cec605a3e56e0d1b7f0a5fa1c23d22a8610479`
(52 files). Its generation HEAD is `8e3173f` and it is first committed in
`5bc2279`; a refreshed manifest after this entry keeps the same aggregate
because the process log and volatile generation fields are excluded.

No GPU command, service action, vendor contact, kernel candidate, or
benchmark was performed. The terminal state remains BLOCKED-VENDOR.

### P-123 — Round 13 review fixes (Gate 2 0-ULP row, reproducible aggregate, override test, measured values)

The Round 13 review found four issues:

- `docs/gate2_harness_spec.md` still gave the same-bf16-`C` fast-mode pass
  criterion as "at most one bf16 ULP (0 expected)", while
  `docs/golden_oracle.md`, `docs/gap0.md`, and the vendor request require
  0 ULP for that case. The row now requires 0 bf16 ULP per element (the
  skipped per-contribution cast is a no-op); `docs/plan_gate1_gate3.md` now
  says exact 0-ULP parity applies only when both arms consume the same bf16
  `C`. The fp32-`C`/contract-B row keeps the measured band plus model QA.
- `tools/build_artifact_manifest.py` included the untracked
  `cited_audit_logs` (`codex_*.log`) in `content_sha256`, so a clean checkout
  could not reproduce the aggregate and a log append silently moved it.
  `aggregate_payload` now excludes `cited_audit_logs` (the logs remain hashed
  in the manifest for provenance), and `content_sha256_note` says so. A new
  test proves that changing or removing a cited log does not move the
  aggregate while a tracked file still does.
- `test_cli_task_root_and_repo_overrides_work` re-passed the spec defaults.
  It now writes a spec whose `mx` repo path does not exist, passes a real
  temp git repo via `--repo mx=<repo>` and a distinct `--task-root <repo>`,
  and asserts the resolved `repo_root` and `task_head_commit` come from the
  overrides (PASS would otherwise be a missing-repo failure).
- `tools/validate_workloads.py` only checked that two `fixed.measured_*`
  keys existed. It now requires finite numeric
  `measured_production_step_us`, `measured_reduce_us_per_step`, and
  `measured_reduce_share_pct`, and checks
  `share == 100 * reduce / step` within 0.01; a test covers a string, a null,
  and inconsistent numeric values.

**Aggregate scheme change.** The aggregate recorded before this entry
(`b71e6154...`) was computed with `cited_audit_logs` included. The R13 scheme
excludes those untracked logs, so earlier aggregates remain historical
records under the old definition and are not expected to recompute with the
current builder; only the manifests committed from this round onward are
reproducible from tracked files.

Checks (CPU only):

```text
python3 -m unittest discover -s tools -p 'test_*.py'
  -> Ran 134 tests ... OK
python3 tools/verify_gate0_evidence.py --task-root . --spec tools/gate0_citations.json \
  --json-out docs/evidence/verify_gate0_local_20261214.json \
  --md-out docs/evidence/verify_gate0_local_20261214.md
  -> overall PASS, exit 0
python3 tools/validate_workloads.py --json-out docs/evidence/workloads_validation_20261214.json
  -> PASS
python3 tools/audit_no_gpu.py --root . --json-out docs/evidence/no_gpu_audit_20261214.json
  -> PASS, attempted 0
python3 tools/check_consistency.py --root . --json-out docs/evidence/consistency_check_20261214.json
  -> PASS
```

The artifact bytes changed (aggregate builder, validator/tests, Gate 2 and
plan docs, refreshed evidence) and the aggregate scheme now excludes the
untracked cited logs, so the stable aggregate moved from `b71e6154...` under
the old scheme to
`601dcb7d43257fb276e9056bc144634ec7742c1666cb5ccbf71d26a41a58fae2`
(52 files). Its generation HEAD is `6cd5657` and it is first committed in
`afb5440`; a refreshed manifest after this entry keeps the same aggregate
because the process log, the cited logs, and volatile generation fields are
excluded.

No GPU command, service action, vendor contact, kernel candidate, or
benchmark was performed. The terminal state remains BLOCKED-VENDOR.

### P-124 — Finalize phase (no code change)

Finalize phase entered after the Codex review passed. The requested
`code-simplifier:code-simplifier` agent is not available in this environment
(the Agent tool reports "not found"), so a read-only general-purpose review
of the base..HEAD diff was used instead. No tracked file was changed: the
package is a verified evidence graph whose every tracked deliverable is
hashed into the manifest, and no functionality-equivalent simplification had
enough readability value to justify regenerating the evidence and manifest
chain. The review was deliberately conservative and applied no refactor.

Final verification (CPU only):

```text
python3 -m unittest discover -s tools -p 'test_*.py'
  -> Ran 134 tests ... OK
python3 tools/verify_gate0_evidence.py --task-root . --spec tools/gate0_citations.json
  -> PASS, exit 0
python3 tools/validate_workloads.py
  -> PASS
python3 tools/audit_no_gpu.py --root .
  -> PASS, attempted 0
python3 tools/check_consistency.py --root .
  -> PASS
```

task5 and task9 are marked completed verified (finalize) in the goal tracker.
The manifest aggregate remains `601dcb7d...` (52 files + 4 logs); this entry
is excluded from the aggregate, and a refreshed manifest keeps the same
value.

No GPU command, service action, vendor contact, kernel candidate, or
benchmark was performed. The terminal state remains BLOCKED-VENDOR.
