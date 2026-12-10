# Results — qwen3_8b__fused_add_rmsnorm_metax

> Historical run. The current ledger records the shape-regime rescore and formal repeat status. See [the current decision](decision.md).

**Verdict: PROMOTE (standalone).** Wall geomean over the 13 production rows
**1.5084x** (target 1.2x), event geomean 1.5257x, min row 1.124x, max 1.849x.
All three summarizer gates pass at the C500 A/A-derived floor **0.96**.
Correctness: 27/27 rows PASS, both mutated buffers verified, residual
bit-exact, tolerance atol=7e-2 rtol=2e-2 never widened.

## Run conditions

- MetaX C500, physical GPU **6** (PCI 0000:3b:00.0,
  UUID GPU-e10795df-ae93-e389-eb71-d7d9026d7d13), idle before (0%, 865 MiB,
  no compute processes) and after (0%, 1121 MiB, no foreign processes).
- torch 2.10.0+metax3.10.1.3, mcTriton 3.6.0, MACA 3.10.1.11.
- Baseline: deployed `sgl_kernel.fused_add_rmsnorm` → flashinfer custom op →
  AOT `flashinfer/data/aot/norm/norm.so` (binary/API baseline).
- Candidate: mcTriton one-program-per-row, fp32 accumulation, cached
  CompiledKernel.run dispatch, raw-stream lookup, num_warps = 2 for
  384 <= M < 1024 else 4 (measured sweep, docs/run_log.md).
- Harness: shared template + MetaX gates + common inner-iteration count
  (both sides max of calibrated counts) + in-place prepare hooks (fresh
  per-call initial states prepared outside the timed region on both sides).
  7 trials, 10 warmups, isolated spawn worker per workload, A/B order
  alternated. Formal run: `bench/results.jsonl`, log `docs/bench_run.log`,
  verdict `docs/verdict.json`.

## Per-row table (medians; wall = primary, event = secondary)

Production rows (13), frozen from the real capture:

| row (M x 4096) | prod calls | b_wall us | c_wall us | wall sp | b_event us | c_event us | event sp |
|---|---|---|---|---|---|---|---|
| decode 1 | 5328 | 12.83 | 11.42 | **1.124** | 11.90 | 10.69 | 1.112 |
| mixed 8 | 1152 | 13.19 | 10.62 | **1.241** | 12.32 | 9.94 | 1.240 |
| mixed 7 | 72 | 13.13 | 10.59 | **1.240** | 12.20 | 9.77 | 1.248 |
| prefill 1291 | 72 | 69.33 | 39.44 | **1.758** | 66.32 | 36.62 | 1.811 |
| prefill 181 | 72 | 15.75 | 10.59 | **1.487** | 14.80 | 9.90 | 1.495 |
| prefill 2251 | 72 | 107.28 | 58.99 | **1.819** | 105.11 | 56.55 | 1.859 |
| prefill 4501 | 72 | 200.98 | 110.77 | **1.814** | 197.25 | 106.38 | 1.854 |
| prefill 46 | 72 | 13.94 | 10.51 | **1.327** | 13.06 | 9.82 | 1.330 |
| prefill 721 | 72 | 41.87 | 22.65 | **1.849** | 40.56 | 21.41 | 1.894 |
| prefill 809 | 72 | 43.44 | 24.40 | **1.780** | 41.86 | 22.96 | 1.824 |
| prefill 8192 | 72 | 366.53 | 200.12 | **1.832** | 358.66 | 193.66 | 1.852 |
| decode 13 | 72 | 13.42 | 10.46 | **1.283** | 12.53 | 9.73 | 1.287 |
| prefill 32 | 72 | 13.84 | 10.13 | **1.367** | 12.76 | 9.25 | 1.379 |

Warmup-only regression rows (9, not in headline): wall speedups 1.230–1.349,
all PASS (M ∈ {4,5,6,10,11,16,20,27,34}).

Headline: **wall geomean 1.5084, min 1.124, max 1.849; event geomean 1.5257.**
Gates: no_failed_rows PASS; wall_geomean_above_1 PASS;
no_unexplained_below_floor (0.96) PASS.

## Reading the numbers

- **Prefill (M >= 721): 1.76–1.85x.** The deployed AOT kernel moves the same
  bytes but reaches only ~0.75 TB/s at M=8192 (358.7 us event for 268.4 MB),
  while the mcTriton kernel reaches ~1.386 TB/s (193.7 us) — near the C500
  effective-bandwidth envelope seen in the wiki's plain-RMSNorm experiment
  (1341 GB/s). The mid-M band (721/809) additionally benefits from the
  measured num_warps=2 occupancy effect (~13% kernel-time vs warps=4/8).
- **Decode/small M: 1.12–1.37x, dispatch-bound.** Both sides are dominated by
  per-call CPU cost. The candidate's cached-run + raw-stream dispatch
  (~7.1 us bare) beats the deployed Python-wrapper + custom-op + AOT path
  (~10.8 us bare); adapter overhead (state-pool cursor, supported() guard)
  narrows the margin. The decode row (M=1, 73% of production calls) reads
  1.124x under the common-inner harness (inner=128): candidate wall samples
  10.76–13.25 us, median 11.42. Under the earlier independent-inner harness
  the same row read 1.237x (candidate inner=256, longer window amortizes the
  end-of-window sync better). This is a window-length/measurement effect, not
  a kernel change; both runs are kept (`docs/results_independent_inner.jsonl`).
  The decode row is below the 1.2 target and is reported as such — the
  headline geomean clears the target on the strength of the prefill rows.
- No row regresses; the minimum production wall speedup is 1.124, far above
  the 0.96 noise floor.

## Correctness summary (docs/correctness_report.json)

- 22 frozen captured rows + 3 edge rows (M=2, M=38, eps=1e-5) + 2 probes:
  **27/27 PASS**, on the tuned candidate.
- Residual: **bit-exact** `bf16(x0+r0)` for baseline AND candidate on every
  row (both error layers 0.00e+00).
- Normalized x: baseline-vs-oracle <= 3.12e-2; candidate-vs-baseline
  <= 3.12e-2; candidate-vs-oracle <= 3.12e-2 (bf16 tolerance 7e-2/2e-2).
- weight unmutated; dtype/device/stride/contiguity/NaN/Inf checks pass;
  mutation checks pass (both buffers change).
- Exact aliasing `x is residual`: candidate matches baseline and the
  `norm(2x)*w` oracle. Strided rows: explicit baseline fallback, exact match.
- Skipped-launch gate: comparator self-test rejects raw unmutated state.

## A/A

- Independent-inner harness (this task, 22/22 PASS): production wall geomean
  1.0046, min 0.999, max 1.010 — timing slots unbiased.
- Common-inner harness re-run: see docs/run_log.md (appended when complete).

## Promotion

`config.toml [promotion] standalone_status = "passed"`. Production integration
is a separate Integration PR (not started): the candidate must replace the
`fused_add_rmsnorm` call inside the deployed SGLang path in an isolated
checkout, preserving the in-place contract on both buffers.
