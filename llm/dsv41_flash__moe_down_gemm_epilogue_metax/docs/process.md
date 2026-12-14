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
