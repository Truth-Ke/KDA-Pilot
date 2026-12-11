# Review of recorded standalone acceptance evidence — qwen3_8b__fused_add_rmsnorm_metax

## Scope and provenance

- Task: MetaX C500 (MACA) in-place `sglang.srt.layers.layernorm.fused_add_rmsnorm` (Qwen3-8B BF16, TP=1, eager, one C500). Candidate route: mcTriton. Baseline: deployed binary/API `sgl_kernel.fused_add_rmsnorm` → flashinfer AOT `norm.so`.
- Review base: commit `83ef92e72179ee479570980df622a87b4ca2e74e` ("Attach recorded MetaX acceptance evidence for formal review"). Parent and measured code snapshot: `4d436974cbbeb4b42dbc20fe3772bbfa8762cf67`. The dedicated ref `refs/heads/kda-base/qwen3_8b__fused_add_rmsnorm_metax-rlcr-deepseek-20261211-101431` points at the review base.
- Evidence: `docs/acceptance_20261210T152829Z/` — independent correctness (27 rows), A/A calibration, two A/B repeats, AA/AB verdict JSONs and summarize logs, `acceptance_report.md`, `floor.txt`, and `manifest.sha256`.
- Manifest digest: `sha256(manifest.sha256)` = `4055597ce860f983cce169a62c5a560944016345b5127e4b7aa8ec99eb314814`. The manifest covers 16 files; the directory holds 17 files (the 16 plus the manifest itself).
- Trust model: the manifest is tamper evidence, not authenticity. The measurements were produced on remote host `10.201.6.8`, container `kezengxiang_sglang`, which this review does not inspect. The review verifies internal consistency, byte-level reproducibility, and binding to the measured commit.
- This review made no GPU, remote-run, or measurement contact. No GPU process, SSH session, remote kernel run, benchmark or correctness rerun, package installation, CUDA initialization, candidate or config edit, or evidence mutation was performed. Raw evidence is byte-identical to the review base. The only network interaction was the plan-mandated (task11) `/humanize:ask-codex` cross-check, used solely to review the recorded evidence and producing no measurement data; the task-specific cross-check requirement governs over the plan's general offline sentence, and the exception is recorded in the goal tracker's Plan Evolution Log.
- Executor and official reviewer model: `deepseek-v41-flash-1017`.

## Verdict

The recorded bundle's formal verdict is **PROMOTE** at the pre-registered A/A-derived floor **0.98**, with all 9 aggregate gates passing across two independent A/B repeats.

For the standalone acceptance decision recorded in this ledger, the result is **PROMOTE (standalone, qualified)**:

- Prefill (M > 8): verified, with margin over the 1.2x advisory target.
- Decode (M ≤ 8): the recorded numbers clear the 1.2x advisory target at the unweighted regime level in both repeats, but the task ledger's quiet-CPU condition was not met (host load1 was ~20–23 on 160 cores and no quiet re-measurement was performed because that is outside this scope). Decode is therefore marked **UNVERIFIED**, and the standalone result carries that qualifier.

## Reproduction results

All judgments were reproduced from the task folder with the same relative result paths used by the bundle commands, so the `retests[].file` fields remained byte-identical.

| Check | Command (abridged) | Expected | Observed |
|---|---|---|---|
| Summarizer self-test | `python3 bench/summarize_results.py --self-test` | exit 0, all 15 `OK` | exit 0, 15/15 OK |
| A/A calibration | `... --results ...results_accept_aa...jsonl --floor 0.98 --json /tmp/review/aa.json` | exit 2, CALIBRATION | exit 2; JSON and stdout byte-identical to bundle |
| A/B formal repeat | `... --results ...results_accept_ab1...jsonl --also ...results_accept_ab2...jsonl --floor 0.98 --json /tmp/review/ab.json` | exit 0, PROMOTE | exit 0, PROMOTE; JSON and stdout byte-identical to bundle |
| Negative control | same AB1 file without `--also` | exit 2, PROVISIONAL | exit 2, PROVISIONAL |
| Report regeneration | copy bundle to `/tmp`, run `make_report.py`, compare | byte-identical | byte-identical (160 lines) |

Floor pre-registration: `floor.txt` records `min_aa_wall_speedup=0.991968` and `floor=0.98` using `rule=trunc2(min_aa_wall_speedup-0.005)`. The A/A run ended at `Thu Dec 10 23:38:13 2026`, before A/B repeat 1 started at `23:39:24`; repeat 1 ended at `23:48:31`, before repeat 2 started at `23:49:29`. The floor was therefore frozen before the A/B judgment.

## Shape regimes

Production rows only (13 rows, 7272 production calls = 6552 decode + 720 prefill; the M=1 row carries 5328 calls). Wall latency is primary; event latency is secondary.

| Regime | Rows | Calls | AB1 wall geo | AB1 event geo | AB1 call-weighted | AB2 wall geo | AB2 event geo | AB2 call-weighted | Lower wall geo | Spread |
|---|---|---|---|---|---|---|---|---|---|---|
| Decode, M ≤ 8 | 3 | 6552 | 1.2709 | 1.2779 | 1.2314 | 1.2139 | 1.2147 | 1.1970 | **1.2139** | 4.691% |
| Prefill, M > 8 | 10 | 720 | 1.6294 | 1.6561 | 1.6294 | 1.6008 | 1.6297 | 1.6008 | **1.6008** | 1.788% |

- The hottest row, M=1 (`decode_bs1__0001`), reads wall speedups **1.2122** (repeat 1) and **1.1849** (repeat 2). The call-weighted decode geomean is **1.2314** and **1.1970** respectively.
- The 9 warmup-only regression rows also pass in both repeats (wall speedups 1.2293–1.3471 in repeat 1; 1.2357–1.3123 in repeat 2).
- All 13 production rows are above the 0.98 floor in both repeats. The minimum production-row wall speedup is 1.1849.
- A/A at the same load shows no timing-slot bias: decode wall geo 0.9994, prefill 1.0008, min row 0.9920.
- The 1.2x target is treated as an advisory per-regime (unweighted) geomean. The decode regime clears it in both repeats (1.2709 / 1.2139), while the call-weighted decode number and the M=1 row fall just below 1.2x in repeat 2. These qualifiers are part of the record, not hidden. Prefill clears the target with margin.

## Correctness

- 27 rows pass: 25 numeric rows plus 2 probes (`probe__alias_x_is_residual__4x4096`, `probe__strided_rows__8x4096_stride8192`). Routes: 26 mcTriton + 1 baseline fallback.
- Frozen tolerance: `atol=7e-2`, `rtol=2e-2`.
- Residual is bit-exact (`bf16(x0+r0)`) on every numeric row in all three error layers: baseline-vs-oracle, candidate-vs-baseline, candidate-vs-oracle. Both mutated buffers are verified; weight is unmutated; shape, dtype, device, stride, contiguity, NaN/Inf, mutation, exact-alias, and strided-fallback checks all pass.
- Tolerance provenance: the run provenance's `settings.atol/rtol = 0.01` is a harness CLI default. The governing task tolerance is `atol=7e-2, rtol=2e-2` from `bench/adapter.py`; the correctness JSON records that tolerance.
- `docs/acceptance_20261210T152829Z/correctness_accept_20261210T152829Z.json` is byte-identical to the tracked `docs/correctness_report.json` (`sha256` `d4a93600a2384165718ffb431e6773485cb595ae3999c3bb3153641c72cd223b`).

## Standalone acceptance criteria — support status

| Criterion from the task prompt | Status | Evidence |
|---|---|---|
| Correctness verified first, tolerance frozen before tuning | Supported | 27/27 rows, tolerance 7e-2/2e-2, JSON byte-identical to tracked report |
| Both mutated buffers verified (normalized output and updated residual) | Supported | Per-row checks; residual bit-exact on all numeric rows |
| In-place contract, aliasing, dtype, stride, device, NaN/Inf | Supported | Alias probe and strided fallback probe pass; per-row check set complete |
| Event and wall latency reported per row | Supported | Raw per-trial samples; per-row medians in the bundle and in this review |
| 1.2x target | Supported at unweighted regime geomean; qualified at call-weighted decode and M=1 | Decode lower 1.2139, prefill lower 1.6008; decode call-weighted 1.1970 (AB2), M=1 1.1849 (AB2) |
| Parity or regression is NO-GO | Supported (no regression) | All 13 production rows above floor 0.98; minimum 1.1849 |
| Missing executable route is BLOCKED | Not applicable | mcTriton route executed; one baseline fallback row for strided input |
| A prefill-only win is a partial result | Supported (not prefill-only) | Decode also wins, subject to the stated qualifiers |
| Both regimes reported | Supported | Decode and prefill tables, including call-weighted values |
| Task-local single-GPU standalone boundary | Supported | Task-local harness, physical GPU 6, no sglang import in measurement workers |
| Quiet-CPU condition for decode numbers | **Not satisfied → decode UNVERIFIED** | Host load1 ~20–23 on 160 cores in all runs; no quiet re-measurement in scope |

## Evidence-to-snapshot binding

- The dedicated review-base ref `refs/heads/kda-base/qwen3_8b__fused_add_rmsnorm_metax-rlcr-deepseek-20261211-101431` resolves to `83ef92e...` and its parent to `4d43697...`. Anchoring the pair to the ref keeps it reproducible after later document commits move `HEAD`.
- `git diff --name-status 4d43697 83ef92e` lists exactly 17 added files, all under `llm/qwen3_8b__fused_add_rmsnorm_metax/docs/acceptance_20261210T152829Z/`.
- Recomputed harness code hash (hash-only logic mirroring `bench/metax_gate.py::run_identity`, ignoring the minted run id): `304f9db5015e2a24b72a78de9f2ae774d08ab25d6bb8882b60d994b59435ea81`, identical in all three provenance records and in `acceptance_report.md`.
- `git archive 4d43697:llm/qwen3_8b__fused_add_rmsnorm_metax` yields exactly 37 files when run from the repository root. Running the same tree path from inside the task folder produces an empty archive because of `git archive`'s current-directory prefix filtering; the review records the repository-root invocation.
- Every embedded `workload` record in all three result files matches `bench/workloads.json` on id, production flag, and observed calls.
- Device identity: physical GPU 6, PCI `0000:3b:00.0`, UUID `GPU-e10795df-ae93-e389-eb71-d7d9026d7d13`. The JSON provenance stores the UUID without the `GPU-` prefix; the report adds it. Both refer to the same card.
- Run identity: AA `22d08c03a5b24878b1a24be52719bc3c` (mode AA), AB1 `cb2705b28b2f42cdbc3387a0d5a3fde2` (mode AB), AB2 `a165067b5deb463eb46ed88a16a5bfbc` (mode AB); 22/22 rows PASSED in each; the two A/B measurement dictionaries are identical on mode, code hash, host, GPU identity, packages, settings, and sampling policy.
- Idle gates: utilization 0.0%, no foreign compute processes after each run; own harness worker filtered. Host load was recorded before and after (load1 ≈ 22.06 / 21.91 / 20.36 before; ≈ 23.57 / 22.89 / 22.30 after; 160 cores). XCORE clock was 428 MHz idle and 1125 MHz under load; power mode Normal.

## Document status

The bundle's floor-0.98 verdict is current. The following artifacts are retained byte-untouched, except `docs/decision.md`, which this review updates; the table records their status relative to the bundle, including one command-path mismatch inside the frozen report and one repo-level index mismatch:

| Artifact | Recorded state | Treatment |
|---|---|---|
| `acceptance_report.md` correctness command (line 140) | Records the original remote staging path `docs/acceptance/correctness_accept_20261210T152829Z.json`; no `docs/acceptance/` directory exists in this tree | The pulled artifact is `docs/acceptance_20261210T152829Z/correctness_accept_20261210T152829Z.json` (48,464 bytes, SHA-256 `d4a93600a2384165718ffb431e6773485cb595ae3999c3bb3153641c72cd223b`), byte-identical to the tracked `docs/correctness_report.json`; the frozen report is intentionally untouched |
| `docs/verdict.json` | Floor 0.96; three legacy gates; headline wall geomean 1.5084 | Historical; superseded by the formal-repeat bundle at floor 0.98 |
| `docs/results.md` | Historical run; headline 1.5084 over 13 rows; floor 0.96 | Historical; its own header already points to the current decision |
| `docs/benchmark_method.md` | Cites floor 0.96 from a sibling task's A/A | Stale for this formal repeat; the bundle's own A/A floor 0.98 governs |
| `docs/run_log.md` | Historical run record | Historical; unchanged |
| `config.toml [promotion] standalone_status` | `pending` | Unchanged by this review; promotion-state changes are outside this review |
| `docs/decision.md` | Previously PROVISIONAL | Updated by this review to the qualified standalone decision |
| `llm/_INDEX_metax.md` (Review status, line 9) | Still lists this task as `Provisional, comparable repeat due`; `llm/README.md` points readers to this index as the current MetaX task list | Stale for this decision: `docs/decision.md` records `PROMOTE (standalone, qualified)`. The index lies outside this review's two-path tracked diff and is intentionally untouched; refresh it in a separate repo-level change |

## Commands and expected outcomes

Executed from the task folder unless noted. Expected exit codes are part of the contract.

```bash
(cd docs/acceptance_20261210T152829Z && sha256sum -c manifest.sha256)            # 16/16 OK
sha256sum docs/acceptance_20261210T152829Z/manifest.sha256                      # record digest
base_ref=refs/heads/kda-base/qwen3_8b__fused_add_rmsnorm_metax-rlcr-deepseek-20261211-101431
git rev-parse "$base_ref"; git rev-parse "$base_ref^"                           # 83ef92e…, 4d43697…
git diff --name-status 4d43697 83ef92e                                          # 17 added evidence files
git -C <repo-root> archive 4d43697:llm/qwen3_8b__fused_add_rmsnorm_metax | tar -t | grep -v '/$' | wc -l   # 37
python3 bench/summarize_results.py --self-test                                  # exit 0
python3 bench/summarize_results.py --results <aa-results> --floor 0.98 --json <tmp>/aa.json   # exit 2
python3 bench/summarize_results.py --results <ab1-results> --also <ab2-results> --floor 0.98 --json <tmp>/ab.json   # exit 0
python3 bench/summarize_results.py --results <ab1-results> --floor 0.98          # exit 2, PROVISIONAL
```

The A/A and A/B JSON outputs and stdout were compared byte-for-byte against `aa_verdict_20261210T152829Z.json`, `verdict_accept_20261210T152829Z.json`, `summarize_aa_20261210T152829Z.log`, and `summarize_ab_20261210T152829Z.log`; all comparisons matched.

## Guardrails observed

- No `bench/benchmark.py`, `bench/correctness.py`, `tests/probe_deployed.py`, `mx-smi`, SSH, remote rsync, package install, CUDA initialization, benchmark or correctness rerun, candidate/config edit, or evidence mutation was used. The sole network interaction was the plan-mandated `/humanize:ask-codex` review-only cross-check (task11), which inspected the recorded artifacts and returned no measurement data.
- No file under `docs/acceptance_20261210T152829Z/` was modified, added, or deleted; the manifest still verifies, and `git diff HEAD` on the bundle is empty.
- The tracked diff for this review is limited to this note and `docs/decision.md`.
- The review is conclusive when the official reviewer records a round with zero blocking findings.
