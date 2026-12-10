# Results — qwen3_8b__fused_add_rmsnorm_metax

**Per-regime verdicts (1.2x target per regime, equal-weight within a regime).**
Decode (M <= 8): **GO** — equal-weight wall geomean **1.2223x**, call-weighted 1.2187x, 3 production rows / 6552 calls (90.1%). Prefill (M > 8): **GO** — equal-weight wall geomean **1.5946x**, call-weighted 1.5946x, 10 production rows / 720 calls (9.9%). There is no cross-regime headline number.

## Run conditions

- MetaX C500, physical GPU **6** (UUID `GPU-e10795df-ae93-e389-eb71-d7d9026d7d13`), idle before (util 0.0%, 864.0 MiB, no foreign processes) and after (see the summary event / `docs/bench_run_clean.log`).
- torch 2.10.0+metax3.10.1.3, mcTriton 3.6.0+metax3.10.1.3torch2.10, MACA 3.10.1.11, sgl_kernel 0.4.6.post1, flashinfer 0.2.6+metax3.10.1.3torch2.10.
- Baseline: deployed `sgl_kernel.fused_add_rmsnorm` -> flashinfer custom op -> AOT `/opt/conda/lib/python3.12/site-packages/flashinfer/data/aot/norm/norm.so` (binary/API baseline, sha256 `5b59e5aff217449c...`).
- Candidate: mcTriton one-program-per-row, fp32 accumulation, cached `CompiledKernel.run` dispatch with raw-stream lookup and a hardened guard; num_warps = 2 for 384 <= M < 1024 else 4.
- Harness: shared template + MetaX gates + common inner-iteration count (both sides max of calibrated counts) + in-place fresh-state prepare hooks; the configured public entry (guarded dispatch included) timed on the candidate side; 7 trials, 10 warmups, isolated spawn worker per workload, A/B order alternated.
- Provenance: git commit `beef7a440b96c23fb25fddbc94cb805d1e08b19a` measured from the clean checkout (dirty=False, status=''); candidate source sha256 `85d2c5ac5ce7c2e9...`, workloads sha256 `29b89d8a70e573eb...`, harness sha256 recorded; formal run `bench/results.jsonl`, log `docs/bench_run_clean.log`.

- First-call cost (trial 0, per worker): candidate median 2.17 s (includes the Triton compile or disk-cache load), baseline median 0.004 s (AOT module load). These are recorded as structured `first_call_us` fields per result row and excluded from the steady-state samples.

## Regime boundary and call counts

- **Decode: captured M <= 8.** Production rows M in {1, 7, 8}; 6552 of 7272 production calls.
- **Prefill: captured M > 8.** The M=13 row captured under `decode_bs1` is classified prefill by its captured M; 720 of 7272 production calls.

## DECODE regime (M <= 8)

| row (M x 4096) | prod calls | b_wall us | c_wall us | wall sp | b_event us | c_event us | event sp |
|---|---|---|---|---|---|---|---|
| 1 | 5328 | 12.92 | 10.62 | **1.217** | 12.02 | 9.95 | 1.209 |
| 7 | 72 | 13.15 | 10.75 | **1.223** | 12.29 | 9.98 | 1.232 |
| 8 | 1152 | 13.23 | 10.79 | **1.226** | 12.31 | 9.93 | 1.240 |

Equal-weight wall geomean **1.2223x** (event 1.2269x), min 1.217, max 1.226. Bootstrap 95% CI [1.2080, 1.2360] over 10000 resamples (low clears the 1.2x target: True). Within-regime call-weighted wall geomean **1.2187x** (bootstrap 95% CI [1.1941, 1.2382]). Verdict: **GO**.

## PREFILL regime (M > 8)

| row (M x 4096) | prod calls | b_wall us | c_wall us | wall sp | b_event us | c_event us | event sp |
|---|---|---|---|---|---|---|---|
| 13 | 72 | 13.25 | 10.65 | **1.244** | 12.43 | 9.89 | 1.257 |
| 32 | 72 | 13.57 | 10.63 | **1.276** | 12.69 | 9.93 | 1.278 |
| 46 | 72 | 13.91 | 11.05 | **1.259** | 12.99 | 10.35 | 1.255 |
| 181 | 72 | 15.78 | 10.66 | **1.481** | 14.88 | 9.97 | 1.493 |
| 721 | 72 | 41.71 | 22.57 | **1.848** | 40.35 | 21.36 | 1.889 |
| 809 | 72 | 43.01 | 24.04 | **1.789** | 41.82 | 22.82 | 1.833 |
| 1291 | 72 | 67.51 | 37.39 | **1.805** | 65.42 | 35.54 | 1.840 |
| 2251 | 72 | 107.27 | 58.70 | **1.827** | 105.15 | 56.55 | 1.859 |
| 4501 | 72 | 200.97 | 111.55 | **1.802** | 196.86 | 107.44 | 1.832 |
| 8192 | 72 | 362.89 | 198.61 | **1.827** | 354.82 | 191.36 | 1.854 |

Equal-weight wall geomean **1.5946x** (event 1.6156x), min 1.244, max 1.848. Bootstrap 95% CI [1.5870, 1.5999] over 10000 resamples (low clears the 1.2x target: True). Within-regime call-weighted wall geomean **1.5946x** (bootstrap 95% CI [1.5870, 1.5999]). Verdict: **GO**.

## Fallback bucket (synthetic rows)

The captured production grid is 100% contiguous bf16 and takes the mcTriton bucket. These synthetic rows exercise the configured public entry's **baseline-fallback** route under the same timing harness; a fallback row is parity by design (the candidate is the deployed baseline plus the entry guard).

| row | layout | b_wall us | c_wall us | wall speedup |
|---|---|---|---|---|
| 4x4096_strided_bf16 | bfloat16 stride (8192, 1) | 13.04 | 13.13 | **0.993** |
| 4x4096_fp16 | float16 contiguous | 11.81 | 11.81 | **1.000** |


## Correctness summary (`docs/correctness_report.json`)

- 44 pass rows and 4 expected-fail negative probes; `all_ok=True`. Both mutated buffers are verified against the baseline and the independent fp32 oracle; return values are None; input/weight pointers are stable; weight bytes are unchanged; raw outputs are finite; dtype/device/stride/contiguity checks pass.
- Frozen bf16 tolerance atol=7e-2, rtol=2e-2 (never widened).
- Coverage: 24 frozen workload rows (22 captured + 2 synthetic fallback) + edge rows M in {2,38}, eps=1e-5, masked N=6144 (EVEN=False), power-of-two N=2048; exact aliasing at M=1/4/8192; strided fallback; 14 guard negatives; busy-default-stream side-stream proof; public-entry fallback (strided + fp16); monkey-patch rejection; baseline `.so`/version drift assertions; state-pool identity/capacity/overflow; alignment/version/arity/device/weight dispatch tests.
- Expected-fail probes: no-residual-store kernel, rounded-residual-variance variant, allocating-new-buffers variant, and weight-mutation variant; all fail the semantic checks as required.
- Benchmark dispatch: 22 row(s) with launch_path=`cached-run`.
- Benchmark dispatch: 2 row(s) via `baseline-fallback` (no mcTriton specialization).

## A/A check and regression floor (`docs/aa_summary.json`)

- decode: wall geomean 1.0039, min 1.0033, max 1.0050 over 3 production rows.
- prefill: wall geomean 1.0041, min 0.9947, max 1.0106 over 10 production rows.
- Each A/A regime carries a bootstrap 95% CI (decode [0.9980, 1.0142], prefill [0.9987, 1.0090]).
- Floor derived from the common-inner A/A minimum 0.9947 (bootstrap 95% CI [0.9624, 0.9986]) minus margin 0.005 = 0.9897 (below the 0.99 cap) by `bench/derive_floor.py`: **0.9897** (same transform over the interval: [0.9574, 0.9900]). The floor policy is the A/A-derived value; the interval shows the A/A trial-noise band.

## Promotion

Machine-readable verdict: `docs/verdict.json` (row set match=True, floor 0.9897), exit code 0. Both regimes must be GO for overall promotion. Production integration is a separate Integration PR (not started).

## Reading the numbers

- **Decode (M <= 8): 1.2223x equal-weight, 1.2187x call-weighted.** The candidate side is the configured public entry, so the measured cost includes its contract-class guard (a cheap key build plus one dispatch-cache lookup on repeat calls) and the cached launch. The remaining decode bound is Python dispatch/glue, not kernel math.
- **Decode margin disclosure.** The regime geomean's bootstrap 95% CI [1.2080, 1.2360] clears the 1.2x target. The M=1 row (73.3% of production calls, 81.3% of decode calls; dispatch-bound) has its own 95% CI [1.1876, 1.2396]; its lower bound is below 1.2x, so the regime GO rests on the equal-weight geomean point estimate and its interval, with that row disclosed, not hidden. The call-weighted interval [1.1941, 1.2382] likewise has a lower bound below 1.2x (M=1 carries 73.3% of production calls, 81.3% of decode calls); it is disclosed as the within-regime serving-weighted view, while the verdict gate remains the equal-weight geomean.
- **Prefill (M > 8): 1.5946x equal-weight and call-weighted.** At M=8192 the candidate event is 191.36 us, within a few percent of the measured four-buffer traffic envelope (`docs/envelope.json`: 191.36 us event, 1.403 TB/s); the deployed AOT baseline is far below it (~0.75 TB/s).
- **No row regresses.** The minimum production wall speedup is 1.217, above the A/A-derived floor 0.9897. The row-set gate pins the full 13-row/7272-call production set and rejects a pruned run.
- **Regime verdicts:** decode **GO** and prefill **GO**. The prior aggregate-headline framing is retired; these two verdicts are the result.

