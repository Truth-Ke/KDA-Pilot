# Results — qwen3_8b__fused_add_rmsnorm_metax

**Per-regime verdicts (1.2x target per regime, equal-weight within a regime).**
Decode (M <= 8): **GO** — equal-weight wall geomean **1.2221x**, call-weighted 1.1933x, 3 production rows / 6552 calls (90.1%). Prefill (M > 8): **GO** — equal-weight wall geomean **1.5921x**, call-weighted 1.5921x, 10 production rows / 720 calls (9.9%). There is no cross-regime headline number.

## Run conditions

- MetaX C500, physical GPU **6** (UUID `GPU-e10795df-ae93-e389-eb71-d7d9026d7d13`), idle before (util 0.0%, 864.0 MiB, no foreign processes) and after (see the summary event / `docs/bench_run_clean.log`).
- torch 2.10.0+metax3.10.1.3, mcTriton 3.6.0+metax3.10.1.3torch2.10, MACA 3.10.1.11, sgl_kernel 0.4.6.post1, flashinfer 0.2.6+metax3.10.1.3torch2.10.
- Baseline: deployed `sgl_kernel.fused_add_rmsnorm` -> flashinfer custom op -> AOT `/opt/conda/lib/python3.12/site-packages/flashinfer/data/aot/norm/norm.so` (binary/API baseline, sha256 `5b59e5aff217449c...`).
- Candidate: mcTriton one-program-per-row, fp32 accumulation, cached `CompiledKernel.run` dispatch with raw-stream lookup and a hardened guard; num_warps = 2 for 384 <= M < 1024 else 4.
- Harness: shared template + MetaX gates + common inner-iteration count (both sides max of calibrated counts) + in-place fresh-state prepare hooks; the configured public entry (guarded dispatch included) timed on the candidate side; 7 trials, 10 warmups, isolated spawn worker per workload, A/B order alternated.
- Provenance: git commit `b0541b74ce0bb798c8081fc7c3954af8da7deb04` measured from the clean checkout (dirty=False, status=''); candidate source sha256 `85d2c5ac5ce7c2e9...`, workloads sha256 `29b89d8a70e573eb...`, harness sha256 recorded; formal run `bench/results.jsonl`, log `docs/bench_run_clean.log`.

- First-call cost (trial 0, per worker): candidate median 2.17 s (includes the Triton compile or disk-cache load), baseline median 0.005 s (AOT module load). These are recorded as structured `first_call_us` fields per result row and excluded from the steady-state samples.

## Regime boundary and call counts

- **Decode: captured M <= 8.** Production rows M in {1, 7, 8}; 6552 of 7272 production calls.
- **Prefill: captured M > 8.** The M=13 row captured under `decode_bs1` is classified prefill by its captured M; 720 of 7272 production calls.

## DECODE regime (M <= 8)

| row (M x 4096) | prod calls | b_wall us | c_wall us | wall sp | b_event us | c_event us | event sp |
|---|---|---|---|---|---|---|---|
| 1 | 5328 | 12.83 | 10.85 | **1.183** | 11.93 | 10.16 | 1.175 |
| 7 | 72 | 13.24 | 10.63 | **1.245** | 12.38 | 9.91 | 1.249 |
| 8 | 1152 | 13.15 | 10.61 | **1.240** | 12.29 | 9.90 | 1.242 |

Equal-weight wall geomean **1.2221x** (event 1.2211x), min 1.183, max 1.245. Bootstrap 95% CI [1.2125, 1.2325] over 10000 resamples (low clears the 1.2x target: True). Within-regime call-weighted wall geomean **1.1933x** (bootstrap 95% CI [1.1751, 1.2126]). Verdict: **GO**.

## PREFILL regime (M > 8)

| row (M x 4096) | prod calls | b_wall us | c_wall us | wall sp | b_event us | c_event us | event sp |
|---|---|---|---|---|---|---|---|
| 13 | 72 | 13.30 | 11.01 | **1.208** | 12.45 | 10.26 | 1.214 |
| 32 | 72 | 13.64 | 10.97 | **1.243** | 12.77 | 10.24 | 1.246 |
| 46 | 72 | 14.10 | 10.65 | **1.324** | 13.06 | 9.89 | 1.320 |
| 181 | 72 | 15.78 | 10.81 | **1.459** | 14.85 | 10.13 | 1.466 |
| 721 | 72 | 41.99 | 22.72 | **1.848** | 40.46 | 21.38 | 1.892 |
| 809 | 72 | 43.10 | 24.11 | **1.787** | 41.88 | 22.82 | 1.835 |
| 1291 | 72 | 68.11 | 37.83 | **1.801** | 65.67 | 35.70 | 1.840 |
| 2251 | 72 | 107.35 | 58.99 | **1.820** | 105.14 | 56.53 | 1.860 |
| 4501 | 72 | 201.18 | 110.77 | **1.816** | 196.93 | 107.09 | 1.839 |
| 8192 | 72 | 363.47 | 198.12 | **1.835** | 355.49 | 191.49 | 1.856 |

Equal-weight wall geomean **1.5921x** (event 1.6123x), min 1.208, max 1.848. Bootstrap 95% CI [1.5830, 1.5967] over 10000 resamples (low clears the 1.2x target: True). Within-regime call-weighted wall geomean **1.5921x** (bootstrap 95% CI [1.5830, 1.5967]). Verdict: **GO**.

## Fallback bucket (synthetic rows)

The captured production grid is 100% contiguous bf16 and takes the mcTriton bucket. These synthetic rows exercise the configured public entry's **baseline-fallback** route under the same timing harness; a fallback row is parity by design (the candidate is the deployed baseline plus the entry guard).

| row | layout | b_wall us | c_wall us | wall speedup |
|---|---|---|---|---|
| 4x4096_strided_bf16 | bfloat16 stride (8192, 1) | 13.06 | 13.10 | **0.997** |
| 4x4096_fp16 | float16 contiguous | 11.78 | 11.83 | **0.996** |


## Correctness summary (`docs/correctness_report.json`)

- 44 pass rows and 4 expected-fail negative probes; `all_ok=True`. Both mutated buffers are verified against the baseline and the independent fp32 oracle; return values are None; input/weight pointers are stable; weight bytes are unchanged; raw outputs are finite; dtype/device/stride/contiguity checks pass.
- Frozen bf16 tolerance atol=7e-2, rtol=2e-2 (never widened).
- Coverage: 24 frozen workload rows (22 captured + 2 synthetic fallback) + edge rows M in {2,38}, eps=1e-5, masked N=6144 (EVEN=False), power-of-two N=2048; exact aliasing at M=1/4/8192; strided fallback; 14 guard negatives; busy-default-stream side-stream proof; public-entry fallback (strided + fp16); monkey-patch rejection; baseline `.so`/version drift assertions; state-pool identity/capacity/overflow; alignment/version/arity/device/weight dispatch tests.
- Expected-fail probes: no-residual-store kernel, rounded-residual-variance variant, allocating-new-buffers variant, and weight-mutation variant; all fail the semantic checks as required.
- Benchmark dispatch: 22 row(s) with launch_path=`cached-run`.
- Benchmark dispatch: 2 row(s) via `baseline-fallback` (no mcTriton specialization).

## A/A check and regression floor (`docs/aa_summary.json`)

- decode: wall geomean 1.0039, min 1.0011, max 1.0060 over 3 production rows.
- prefill: wall geomean 1.0048, min 0.9987, max 1.0133 over 10 production rows.
- Each A/A regime carries a bootstrap 95% CI (decode [0.9978, 1.0149], prefill [1.0020, 1.0100]).
- Floor derived from the common-inner A/A minimum 0.9987 (bootstrap 95% CI [0.9843, 0.9998]) minus margin 0.005 = 0.9937, then capped at 0.99 by `bench/derive_floor.py`: **0.9900** (same transform over the interval: [0.9793, 0.9900]). The floor policy value stays 0.99; the interval shows the A/A trial-noise band.

## Promotion

Machine-readable verdict: `docs/verdict.json` (row set match=True, floor 0.99), exit code 0. Both regimes must be GO for overall promotion. Production integration is a separate Integration PR (not started).

## Reading the numbers

- **Decode (M <= 8): 1.2221x equal-weight, 1.1933x call-weighted.** The candidate side is the configured public entry, so the measured cost includes its contract-class guard (a cheap key build plus one dispatch-cache lookup on repeat calls) and the cached launch. The remaining decode bound is Python dispatch/glue, not kernel math.
- **Decode margin disclosure.** The regime geomean's bootstrap 95% CI [1.2125, 1.2325] clears the 1.2x target. The M=1 row (90.1% of production calls, dispatch-bound) has its own 95% CI [1.1608, 1.2070]; its lower bound is below 1.2x, so the regime GO rests on the equal-weight geomean point estimate and its interval, with that row disclosed, not hidden. The call-weighted interval [1.1751, 1.2126] likewise has a lower bound below 1.2x (M=1 carries 90.1% of the calls); it is disclosed as the within-regime serving-weighted view, while the verdict gate remains the equal-weight geomean.
- **Prefill (M > 8): 1.5921x equal-weight and call-weighted.** At M=8192 the candidate event is 191.49 us, within a few percent of the measured four-buffer traffic envelope (`docs/envelope.json`: 185.95 us event, 1.444 TB/s); the deployed AOT baseline is far below it (~0.75 TB/s).
- **No row regresses.** The minimum production wall speedup is 1.183, above the A/A-derived floor 0.99. The row-set gate pins the full 13-row/7272-call production set and rejects a pruned run.
- **Regime verdicts:** decode **GO** and prefill **GO**. The prior aggregate-headline framing is retired; these two verdicts are the result.

