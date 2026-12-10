# Results — qwen3_8b__fused_add_rmsnorm_metax

**Per-regime verdicts (1.2x target per regime, equal-weight within a regime).**
Decode (M <= 8): **GO** — equal-weight wall geomean **1.2130x**, call-weighted 1.2140x, 3 production rows / 6552 calls (90.1%). Prefill (M > 8): **GO** — equal-weight wall geomean **1.5987x**, call-weighted 1.5987x, 10 production rows / 720 calls (9.9%). There is no cross-regime headline number.

## Run conditions

- MetaX C500, physical GPU **6** (UUID `GPU-e10795df-ae93-e389-eb71-d7d9026d7d13`), idle before (util 0.0%, 864.0 MiB, no foreign processes) and after (see the summary event / `docs/bench_run_clean.log`).
- torch 2.10.0+metax3.10.1.3, mcTriton 3.6.0+metax3.10.1.3torch2.10, MACA 3.10.1.11, sgl_kernel 0.4.6.post1, flashinfer 0.2.6+metax3.10.1.3torch2.10.
- Baseline: deployed `sgl_kernel.fused_add_rmsnorm` -> flashinfer custom op -> AOT `/opt/conda/lib/python3.12/site-packages/flashinfer/data/aot/norm/norm.so` (binary/API baseline, sha256 `5b59e5aff217449c...`).
- Candidate: mcTriton one-program-per-row, fp32 accumulation, cached `CompiledKernel.run` dispatch with raw-stream lookup and a hardened guard; num_warps = 2 for 384 <= M < 1024 else 4.
- Harness: shared template + MetaX gates + common inner-iteration count (both sides max of calibrated counts) + in-place fresh-state prepare hooks; the configured public entry (guarded dispatch included) timed on the candidate side; 7 trials, 10 warmups, isolated spawn worker per workload, A/B order alternated.
- Provenance: git commit `da54f2510f82dfcd65c0fb8c55c8e9ff6b10a48b` measured from the clean checkout (dirty=False, status=''); candidate source sha256 `85d2c5ac5ce7c2e9...`, workloads sha256 `29b89d8a70e573eb...`, harness sha256 recorded; formal run `bench/results.jsonl`, log `docs/bench_run_clean.log`.

- First-call cost (trial 0, per worker): candidate median 2.18 s (includes the Triton compile or disk-cache load), baseline median 0.004 s (AOT module load). These are recorded as structured `first_call_us` fields per result row and excluded from the steady-state samples.

## Regime boundary and call counts

- **Decode: captured M <= 8.** Production rows M in {1, 7, 8}; 6552 of 7272 production calls.
- **Prefill: captured M > 8.** The M=13 row captured under `decode_bs1` is classified prefill by its captured M; 720 of 7272 production calls.

## DECODE regime (M <= 8)

| row (M x 4096) | prod calls | b_wall us | c_wall us | wall sp | b_event us | c_event us | event sp |
|---|---|---|---|---|---|---|---|
| 1 | 5328 | 12.92 | 10.62 | **1.216** | 12.03 | 9.97 | 1.207 |
| 7 | 72 | 13.08 | 10.74 | **1.218** | 12.23 | 10.04 | 1.219 |
| 8 | 1152 | 13.12 | 10.88 | **1.206** | 12.25 | 10.09 | 1.213 |

Equal-weight wall geomean **1.2130x** (event 1.2130x), min 1.206, max 1.218. Bootstrap 95% CI [1.2051, 1.2250] over 10000 resamples (low clears the 1.2x target: True). Within-regime call-weighted wall geomean **1.2140x** (bootstrap 95% CI [1.2045, 1.2338]). Verdict: **GO**.

## PREFILL regime (M > 8)

| row (M x 4096) | prod calls | b_wall us | c_wall us | wall sp | b_event us | c_event us | event sp |
|---|---|---|---|---|---|---|---|
| 13 | 72 | 13.22 | 10.79 | **1.226** | 12.39 | 10.04 | 1.234 |
| 32 | 72 | 13.64 | 10.81 | **1.262** | 12.75 | 10.08 | 1.265 |
| 46 | 72 | 14.05 | 10.80 | **1.301** | 13.05 | 10.09 | 1.294 |
| 181 | 72 | 15.77 | 10.59 | **1.489** | 14.85 | 9.92 | 1.497 |
| 721 | 72 | 41.70 | 22.48 | **1.855** | 40.38 | 21.28 | 1.898 |
| 809 | 72 | 42.94 | 23.96 | **1.792** | 41.72 | 22.76 | 1.833 |
| 1291 | 72 | 67.70 | 37.48 | **1.806** | 65.58 | 35.46 | 1.850 |
| 2251 | 72 | 107.30 | 58.86 | **1.823** | 105.06 | 56.59 | 1.857 |
| 4501 | 72 | 201.31 | 110.97 | **1.814** | 196.82 | 107.28 | 1.835 |
| 8192 | 72 | 364.60 | 199.05 | **1.832** | 356.10 | 191.78 | 1.857 |

Equal-weight wall geomean **1.5987x** (event 1.6181x), min 1.226, max 1.855. Bootstrap 95% CI [1.5884, 1.6042] over 10000 resamples (low clears the 1.2x target: True). Within-regime call-weighted wall geomean **1.5987x** (bootstrap 95% CI [1.5884, 1.6042]). Verdict: **GO**.

## Fallback bucket (synthetic rows)

The captured production grid is 100% contiguous bf16 and takes the mcTriton bucket. These synthetic rows exercise the configured public entry's **baseline-fallback** route under the same timing harness; a fallback row is parity by design (the candidate is the deployed baseline plus the entry guard).

| row | layout | b_wall us | c_wall us | wall speedup |
|---|---|---|---|---|
| 4x4096_strided_bf16 | bfloat16 stride (8192, 1) | 13.08 | 13.14 | **0.996** |
| 4x4096_fp16 | float16 contiguous | 11.70 | 11.73 | **0.997** |


## Correctness summary (`docs/correctness_report.json`)

- 44 pass rows and 4 expected-fail negative probes; `all_ok=True`. Both mutated buffers are verified against the baseline and the independent fp32 oracle; return values are None; input/weight pointers are stable; weight bytes are unchanged; raw outputs are finite; dtype/device/stride/contiguity checks pass.
- Frozen bf16 tolerance atol=7e-2, rtol=2e-2 (never widened).
- Coverage: 24 frozen workload rows (22 captured + 2 synthetic fallback) + edge rows M in {2,38}, eps=1e-5, masked N=6144 (EVEN=False), power-of-two N=2048; exact aliasing at M=1/4/8192; strided fallback; 14 guard negatives; busy-default-stream side-stream proof; public-entry fallback (strided + fp16); monkey-patch rejection; baseline `.so`/version drift assertions; state-pool identity/capacity/overflow; alignment/version/arity/device/weight dispatch tests.
- Expected-fail probes: no-residual-store kernel, rounded-residual-variance variant, allocating-new-buffers variant, and weight-mutation variant; all fail the semantic checks as required.
- Benchmark dispatch: 22 row(s) with launch_path=`cached-run`.
- Benchmark dispatch: 2 row(s) via `baseline-fallback` (no mcTriton specialization).

## A/A check and regression floor (`docs/aa_summary.json`)

- decode: wall geomean 1.0018, min 0.9981, max 1.0043 over 3 production rows.
- prefill: wall geomean 1.0045, min 0.9986, max 1.0126 over 10 production rows.
- Each A/A regime carries a bootstrap 95% CI (decode [0.9957, 1.0134], prefill [1.0013, 1.0086]).
- Floor derived from the common-inner A/A minimum 0.9981 (bootstrap 95% CI [0.9815, 0.9986]) minus margin 0.005 = 0.9931, then capped at 0.99 by `bench/derive_floor.py`: **0.9900** (same transform over the interval: [0.9765, 0.9900]). The floor policy value stays 0.99; the interval shows the A/A trial-noise band.

## Promotion

Machine-readable verdict: `docs/verdict.json` (row set match=True, floor 0.99), exit code 0. Both regimes must be GO for overall promotion. Production integration is a separate Integration PR (not started).

## Reading the numbers

- **Decode (M <= 8): 1.2130x equal-weight, 1.2140x call-weighted.** The candidate side is the configured public entry, so the measured cost includes its contract-class guard (a cheap key build plus one dispatch-cache lookup on repeat calls) and the cached launch. The remaining decode bound is Python dispatch/glue, not kernel math.
- **Decode margin disclosure.** The regime geomean's bootstrap 95% CI [1.2051, 1.2250] clears the 1.2x target. The M=1 row (73.3% of production calls, 81.3% of decode calls; dispatch-bound) has its own 95% CI [1.2046, 1.2392]; its lower bound also clears 1.2x. 
- **Prefill (M > 8): 1.5987x equal-weight and call-weighted.** At M=8192 the candidate event is 191.78 us, within a few percent of the measured four-buffer traffic envelope (`docs/envelope.json`: 187.58 us event, 1.431 TB/s); the deployed AOT baseline is far below it (~0.75 TB/s).
- **No row regresses.** The minimum production wall speedup is 1.206, above the A/A-derived floor 0.99. The row-set gate pins the full 13-row/7272-call production set and rejects a pruned run.
- **Regime verdicts:** decode **GO** and prefill **GO**. The prior aggregate-headline framing is retired; these two verdicts are the result.

