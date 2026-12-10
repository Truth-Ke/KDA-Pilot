# Results — qwen3_8b__fused_add_rmsnorm_metax

**Per-regime verdicts (1.2x target per regime, equal-weight within a regime).**
Decode (M <= 8): **GO** — equal-weight wall geomean **1.2178x**, call-weighted 1.1998x, 3 production rows / 6552 calls (90.1%). Prefill (M > 8): **GO** — equal-weight wall geomean **1.5959x**, call-weighted 1.5959x, 10 production rows / 720 calls (9.9%). There is no cross-regime headline number.

## Run conditions

- MetaX C500, physical GPU **6** (UUID `GPU-e10795df-ae93-e389-eb71-d7d9026d7d13`), idle before (util 0.0%, 864.0 MiB, no foreign processes) and after (see the summary event / `docs/bench_run_clean.log`).
- torch 2.10.0+metax3.10.1.3, mcTriton 3.6.0+metax3.10.1.3torch2.10, MACA 3.10.1.11, sgl_kernel 0.4.6.post1, flashinfer 0.2.6+metax3.10.1.3torch2.10.
- Baseline: deployed `sgl_kernel.fused_add_rmsnorm` -> flashinfer custom op -> AOT `/opt/conda/lib/python3.12/site-packages/flashinfer/data/aot/norm/norm.so` (binary/API baseline, sha256 `5b59e5aff217449c...`).
- Candidate: mcTriton one-program-per-row, fp32 accumulation, cached `CompiledKernel.run` dispatch with raw-stream lookup and a hardened guard; num_warps = 2 for 384 <= M < 1024 else 4.
- Harness: shared template + MetaX gates + common inner-iteration count (both sides max of calibrated counts) + in-place fresh-state prepare hooks; the configured public entry (guarded dispatch included) timed on the candidate side; 7 trials, 10 warmups, isolated spawn worker per workload, A/B order alternated.
- Provenance: git commit `1d759d6487a8e8ff2ea45a0c12daf5a95d1d1b1a` measured from the clean checkout (dirty=False, status=''); candidate source sha256 `85d2c5ac5ce7c2e9...`, workloads sha256 `29b89d8a70e573eb...`, harness sha256 recorded; formal run `bench/results.jsonl`, log `docs/bench_run_clean.log`.

- First-call cost (trial 0, per worker): candidate median 2.17 s (includes the Triton compile or disk-cache load), baseline median 0.004 s (AOT module load). These are recorded as structured `first_call_us` fields per result row and excluded from the steady-state samples.

## Regime boundary and call counts

- **Decode: captured M <= 8.** Production rows M in {1, 7, 8}; 6552 of 7272 production calls.
- **Prefill: captured M > 8.** The M=13 row captured under `decode_bs1` is classified prefill by its captured M; 720 of 7272 production calls.

## DECODE regime (M <= 8)

| row (M x 4096) | prod calls | b_wall us | c_wall us | wall sp | b_event us | c_event us | event sp |
|---|---|---|---|---|---|---|---|
| 1 | 5328 | 12.89 | 10.80 | **1.194** | 12.01 | 10.13 | 1.186 |
| 7 | 72 | 13.10 | 10.62 | **1.234** | 12.25 | 9.89 | 1.239 |
| 8 | 1152 | 13.21 | 10.78 | **1.226** | 12.41 | 10.05 | 1.235 |

Equal-weight wall geomean **1.2178x** (event 1.2195x), min 1.194, max 1.234. Bootstrap 95% CI [1.2059, 1.2303] over 10000 resamples (low clears the 1.2x target: True). Within-regime call-weighted wall geomean **1.1998x** (bootstrap 95% CI [1.1828, 1.2256]). Verdict: **GO**.

## PREFILL regime (M > 8)

| row (M x 4096) | prod calls | b_wall us | c_wall us | wall sp | b_event us | c_event us | event sp |
|---|---|---|---|---|---|---|---|
| 13 | 72 | 13.31 | 10.72 | **1.242** | 12.51 | 9.94 | 1.258 |
| 32 | 72 | 13.61 | 10.88 | **1.251** | 12.73 | 10.21 | 1.247 |
| 46 | 72 | 13.82 | 10.65 | **1.298** | 12.93 | 9.97 | 1.297 |
| 181 | 72 | 15.64 | 10.62 | **1.473** | 14.75 | 9.96 | 1.481 |
| 721 | 72 | 41.70 | 22.50 | **1.853** | 40.51 | 21.33 | 1.899 |
| 809 | 72 | 42.96 | 23.95 | **1.793** | 41.75 | 22.74 | 1.836 |
| 1291 | 72 | 67.79 | 37.62 | **1.802** | 65.63 | 35.57 | 1.845 |
| 2251 | 72 | 107.36 | 58.98 | **1.820** | 105.31 | 56.66 | 1.859 |
| 4501 | 72 | 200.88 | 110.85 | **1.812** | 196.90 | 107.26 | 1.836 |
| 8192 | 72 | 362.83 | 198.63 | **1.827** | 354.88 | 191.81 | 1.850 |

Equal-weight wall geomean **1.5959x** (event 1.6173x), min 1.242, max 1.853. Bootstrap 95% CI [1.5884, 1.6020] over 10000 resamples (low clears the 1.2x target: True). Within-regime call-weighted wall geomean **1.5959x** (bootstrap 95% CI [1.5884, 1.6020]). Verdict: **GO**.

## Fallback bucket (synthetic rows)

The captured production grid is 100% contiguous bf16 and takes the mcTriton bucket. These synthetic rows exercise the configured public entry's **baseline-fallback** route under the same timing harness; a fallback row is parity by design (the candidate is the deployed baseline plus the entry guard).

| row | layout | b_wall us | c_wall us | wall speedup |
|---|---|---|---|---|
| 4x4096_strided_bf16 | bfloat16 stride (8192, 1) | 13.02 | 13.06 | **0.997** |
| 4x4096_fp16 | float16 contiguous | 11.94 | 11.98 | **0.996** |


## Correctness summary (`docs/correctness_report.json`)

- 44 pass rows and 4 expected-fail negative probes; `all_ok=True`. Both mutated buffers are verified against the baseline and the independent fp32 oracle; return values are None; input/weight pointers are stable; weight bytes are unchanged; raw outputs are finite; dtype/device/stride/contiguity checks pass.
- Frozen bf16 tolerance atol=7e-2, rtol=2e-2 (never widened).
- Coverage: 24 frozen workload rows (22 captured + 2 synthetic fallback) + edge rows M in {2,38}, eps=1e-5, masked N=6144 (EVEN=False), power-of-two N=2048; exact aliasing at M=1/4/8192; strided fallback; 14 guard negatives; busy-default-stream side-stream proof; public-entry fallback (strided + fp16); monkey-patch rejection; baseline `.so`/version drift assertions; state-pool identity/capacity/overflow; alignment/version/arity/device/weight dispatch tests.
- Expected-fail probes: no-residual-store kernel, rounded-residual-variance variant, allocating-new-buffers variant, and weight-mutation variant; all fail the semantic checks as required.
- Benchmark dispatch: 22 row(s) with launch_path=`cached-run`.
- Benchmark dispatch: 2 row(s) via `baseline-fallback` (no mcTriton specialization).

## A/A check and regression floor (`docs/aa_summary.json`)

- decode: wall geomean 1.0042, min 1.0015, max 1.0079 over 3 production rows.
- prefill: wall geomean 1.0046, min 0.9982, max 1.0161 over 10 production rows.
- Each A/A regime carries a bootstrap 95% CI (decode [0.9965, 1.0144], prefill [1.0015, 1.0096]).
- Floor derived from the common-inner A/A minimum 0.9982 (bootstrap 95% CI [0.9829, 0.9997]) minus margin 0.005 = 0.9932 (capped at 0.99) by `bench/derive_floor.py`: **0.9900** (same transform over the interval: [0.9779, 0.9900]). The floor policy is the A/A-derived value; the interval shows the A/A trial-noise band.

## Promotion

Machine-readable verdict: `docs/verdict.json` (row set match=True, floor 0.9900), exit code 0. Both regimes must be GO for overall promotion. Production integration is a separate Integration PR (not started).

## Reading the numbers

- **Decode (M <= 8): 1.2178x equal-weight, 1.1998x call-weighted.** The candidate side is the configured public entry, so the measured cost includes its contract-class guard (a cheap key build plus one dispatch-cache lookup on repeat calls) and the cached launch. The remaining decode bound is Python dispatch/glue, not kernel math.
- **Decode margin disclosure.** The regime geomean's bootstrap 95% CI [1.2059, 1.2303] clears the 1.2x target. The M=1 row (73.3% of production calls, 81.3% of decode calls; dispatch-bound) has its own 95% CI [1.1739, 1.2252]; its lower bound is below 1.2x, so the regime GO rests on the equal-weight geomean point estimate and its interval, with that row disclosed, not hidden. The call-weighted interval [1.1828, 1.2256] likewise has a lower bound below 1.2x (M=1 carries 73.3% of production calls, 81.3% of decode calls); it is disclosed as the within-regime serving-weighted view, while the verdict gate remains the equal-weight geomean.
- **Prefill (M > 8): 1.5959x equal-weight and call-weighted.** At M=8192 the candidate event is 191.81 us, within a few percent of the measured four-buffer traffic envelope (`docs/envelope.json`: 185.79 us event, 1.445 TB/s); the deployed AOT baseline is far below it (~0.75 TB/s).
- **No row regresses.** The minimum production wall speedup is 1.194, above the A/A-derived floor 0.9900. The row-set gate pins the full 13-row/7272-call production set and rejects a pruned run.
- **Regime verdicts:** decode **GO** and prefill **GO**. The prior aggregate-headline framing is retired; these two verdicts are the result.

