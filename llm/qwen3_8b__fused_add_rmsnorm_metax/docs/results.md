# Results — qwen3_8b__fused_add_rmsnorm_metax

**Per-regime verdicts (1.2x target per regime, equal-weight within a regime).**
Decode (M <= 8): **GO** — equal-weight wall geomean **1.2175x**, call-weighted 1.2091x, 3 production rows / 6552 calls (90.1%). Prefill (M > 8): **GO** — equal-weight wall geomean **1.5948x**, call-weighted 1.5948x, 10 production rows / 720 calls (9.9%). There is no cross-regime headline number.

## Run conditions

- MetaX C500, physical GPU **6** (UUID `GPU-e10795df-ae93-e389-eb71-d7d9026d7d13`), idle before (util 0.0%, 864.0 MiB, no foreign processes) and after (see the summary event / `docs/bench_run_clean.log`).
- torch 2.10.0+metax3.10.1.3, mcTriton 3.6.0+metax3.10.1.3torch2.10, MACA 3.10.1.11, sgl_kernel 0.4.6.post1, flashinfer 0.2.6+metax3.10.1.3torch2.10.
- Baseline: deployed `sgl_kernel.fused_add_rmsnorm` -> flashinfer custom op -> AOT `/opt/conda/lib/python3.12/site-packages/flashinfer/data/aot/norm/norm.so` (binary/API baseline, sha256 `5b59e5aff217449c...`).
- Candidate: mcTriton one-program-per-row, fp32 accumulation, cached `CompiledKernel.run` dispatch with raw-stream lookup and a hardened guard; num_warps = 2 for 384 <= M < 1024 else 4.
- Harness: shared template + MetaX gates + common inner-iteration count (both sides max of calibrated counts) + in-place fresh-state prepare hooks; the configured public entry (guarded dispatch included) timed on the candidate side; 7 trials, 10 warmups, isolated spawn worker per workload, A/B order alternated.
- Provenance: git commit `f6d4865d346d72b6c444c671196ed756bec1707e` measured from the clean checkout (dirty=False, status=''); candidate source sha256 `85d2c5ac5ce7c2e9...`, workloads sha256 `29b89d8a70e573eb...`, harness sha256 recorded; formal run `bench/results.jsonl`, log `docs/bench_run_clean.log`.

## Regime boundary and call counts

- **Decode: captured M <= 8.** Production rows M in {1, 7, 8}; 6552 of 7272 production calls.
- **Prefill: captured M > 8.** The M=13 row captured under `decode_bs1` is classified prefill by its captured M; 720 of 7272 production calls.

## DECODE regime (M <= 8)

| row (M x 4096) | prod calls | b_wall us | c_wall us | wall sp | b_event us | c_event us | event sp |
|---|---|---|---|---|---|---|---|
| 1 | 5328 | 12.91 | 10.70 | **1.206** | 12.02 | 9.99 | 1.203 |
| 7 | 72 | 13.20 | 10.80 | **1.223** | 12.33 | 10.06 | 1.225 |
| 8 | 1152 | 13.27 | 10.84 | **1.224** | 12.45 | 10.19 | 1.221 |

Equal-weight wall geomean **1.2175x** (event 1.2167x), min 1.206, max 1.224. Bootstrap 95% CI [1.2071, 1.2298] over 10000 resamples (low clears the 1.2x target: True). Within-regime call-weighted wall geomean **1.2091x**. Verdict: **GO**.

## PREFILL regime (M > 8)

| row (M x 4096) | prod calls | b_wall us | c_wall us | wall sp | b_event us | c_event us | event sp |
|---|---|---|---|---|---|---|---|
| 13 | 72 | 13.34 | 10.80 | **1.235** | 12.53 | 10.03 | 1.249 |
| 32 | 72 | 13.62 | 10.80 | **1.262** | 12.73 | 9.98 | 1.276 |
| 46 | 72 | 13.93 | 10.69 | **1.303** | 13.04 | 10.00 | 1.304 |
| 181 | 72 | 15.79 | 10.78 | **1.464** | 14.85 | 10.10 | 1.470 |
| 721 | 72 | 41.76 | 22.64 | **1.845** | 40.38 | 21.42 | 1.885 |
| 809 | 72 | 43.21 | 24.00 | **1.800** | 41.98 | 22.79 | 1.842 |
| 1291 | 72 | 67.89 | 37.64 | **1.804** | 65.60 | 35.59 | 1.843 |
| 2251 | 72 | 107.23 | 58.80 | **1.824** | 105.14 | 56.51 | 1.861 |
| 4501 | 72 | 201.61 | 111.27 | **1.812** | 196.86 | 107.26 | 1.835 |
| 8192 | 72 | 363.77 | 201.02 | **1.810** | 355.78 | 193.95 | 1.834 |

Equal-weight wall geomean **1.5948x** (event 1.6174x), min 1.235, max 1.845. Bootstrap 95% CI [1.5851, 1.6003] over 10000 resamples (low clears the 1.2x target: True). Within-regime call-weighted wall geomean **1.5948x**. Verdict: **GO**.

## Fallback bucket (synthetic rows)

The captured production grid is 100% contiguous bf16 and takes the mcTriton bucket. These synthetic rows exercise the configured public entry's **baseline-fallback** route under the same timing harness; a fallback row is parity by design (the candidate is the deployed baseline plus the entry guard).

| row | layout | b_wall us | c_wall us | wall speedup |
|---|---|---|---|---|
| 4x4096_strided_bf16 | bfloat16 stride (8192, 1) | 13.02 | 13.06 | **0.997** |
| 4x4096_fp16 | float16 contiguous | 11.81 | 11.81 | **1.000** |


## Correctness summary (`docs/correctness_report.json`)

- 44 pass rows and 4 expected-fail negative probes; `all_ok=True`. Both mutated buffers are verified against the baseline and the independent fp32 oracle; return values are None; input/weight pointers are stable; weight bytes are unchanged; raw outputs are finite; dtype/device/stride/contiguity checks pass.
- Frozen bf16 tolerance atol=7e-2, rtol=2e-2 (never widened).
- Coverage: 24 frozen workload rows (22 captured + 2 synthetic fallback) + edge rows M in {2,38}, eps=1e-5, masked N=6144 (EVEN=False), power-of-two N=2048; exact aliasing at M=1/4/8192; strided fallback; 14 guard negatives; busy-default-stream side-stream proof; public-entry fallback (strided + fp16); monkey-patch rejection; baseline `.so`/version drift assertions; state-pool identity/capacity/overflow; alignment/version/arity/device/weight dispatch tests.
- Expected-fail probes: no-residual-store kernel, rounded-residual-variance variant, allocating-new-buffers variant, and weight-mutation variant; all fail the semantic checks as required.
- Benchmark dispatch: 22 row(s) with launch_path=`cached-run`.
- Benchmark dispatch: 2 row(s) via `baseline-fallback` (no mcTriton specialization).

## A/A check and regression floor (`docs/aa_summary.json`)

- decode: wall geomean 1.0036, min 0.9987, max 1.0095 over 3 production rows.
- prefill: wall geomean 1.0058, min 0.9995, max 1.0147 over 10 production rows.
- Each A/A regime carries a bootstrap 95% CI (decode [0.9966, 1.0129], prefill [1.0014, 1.0088]).
- Floor derived from the common-inner A/A minimum 0.9987 (bootstrap 95% CI [0.9813, 0.9995]) minus margin 0.005 = 0.9937, then capped at 0.99 by `bench/derive_floor.py`: **0.9900** (same transform over the interval: [0.9763, 0.9900]). The floor policy value stays 0.99; the interval shows the A/A trial-noise band.

## Promotion

Machine-readable verdict: `docs/verdict.json` (row set match=True, floor 0.99), exit code 0. Both regimes must be GO for overall promotion. Production integration is a separate Integration PR (not started).

## Reading the numbers

- **Decode (M <= 8): 1.2175x equal-weight, 1.2091x call-weighted.** The candidate side is the configured public entry, so the measured cost includes its contract-class guard (a cheap key build plus one dispatch-cache lookup on repeat calls) and the cached launch. The remaining decode bound is Python dispatch/glue, not kernel math.
- **Decode margin disclosure.** The regime geomean's bootstrap 95% CI [1.2071, 1.2298] clears the 1.2x target. The M=1 row (90.1% of production calls, dispatch-bound) has its own 95% CI [1.1890, 1.2354]; its lower bound is below 1.2x, so the regime GO rests on the equal-weight geomean point estimate and its interval, with that row disclosed, not hidden.
- **Prefill (M > 8): 1.5948x equal-weight and call-weighted.** At M=8192 the candidate event is 193.95 us, within a few percent of the measured four-buffer traffic envelope (`docs/envelope.json`: 185.92 us event, 1.444 TB/s); the deployed AOT baseline is far below it (~0.75 TB/s).
- **No row regresses.** The minimum production wall speedup is 1.206, above the A/A-derived floor 0.99. The row-set gate pins the full 13-row/7272-call production set and rejects a pruned run.
- **Regime verdicts:** decode **GO** and prefill **GO**. The prior aggregate-headline framing is retired; these two verdicts are the result.

