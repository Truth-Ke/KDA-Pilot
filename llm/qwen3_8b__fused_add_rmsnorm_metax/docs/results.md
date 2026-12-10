# Results — qwen3_8b__fused_add_rmsnorm_metax

**Per-regime verdicts (1.2x target per regime, equal-weight within a regime).**
Decode (M <= 8): **GO** — equal-weight wall geomean **1.2198x**, call-weighted 1.2028x, 3 production rows / 6552 calls (90.1%). Prefill (M > 8): **GO** — equal-weight wall geomean **1.5984x**, call-weighted 1.5984x, 10 production rows / 720 calls (9.9%). There is no cross-regime headline number.

## Run conditions

- MetaX C500, physical GPU **6** (UUID `GPU-e10795df-ae93-e389-eb71-d7d9026d7d13`), idle before (util 0.0%, 864.0 MiB, no foreign processes) and after (see the summary event / `docs/bench_run_clean.log`).
- torch 2.10.0+metax3.10.1.3, mcTriton 3.6.0+metax3.10.1.3torch2.10, MACA 3.10.1.11, sgl_kernel 0.4.6.post1, flashinfer 0.2.6+metax3.10.1.3torch2.10.
- Baseline: deployed `sgl_kernel.fused_add_rmsnorm` -> flashinfer custom op -> AOT `/opt/conda/lib/python3.12/site-packages/flashinfer/data/aot/norm/norm.so` (binary/API baseline, sha256 `5b59e5aff217449c...`).
- Candidate: mcTriton one-program-per-row, fp32 accumulation, cached `CompiledKernel.run` dispatch with raw-stream lookup and a hardened guard; num_warps = 2 for 384 <= M < 1024 else 4.
- Harness: shared template + MetaX gates + common inner-iteration count (both sides max of calibrated counts) + in-place fresh-state prepare hooks; the configured public entry (guarded dispatch included) timed on the candidate side; 7 trials, 10 warmups, isolated spawn worker per workload, A/B order alternated.
- Provenance: git commit `4eb43cfe00127cb7df318942f433c5444b4338d7` measured from the clean checkout (dirty=False, status=''); candidate source sha256 `85d2c5ac5ce7c2e9...`, workloads sha256 `29b89d8a70e573eb...`, harness sha256 recorded; formal run `bench/results.jsonl`, log `docs/bench_run_clean.log`.

- First-call cost (trial 0, per worker): candidate median 2.17 s (includes the Triton compile or disk-cache load), baseline median 0.005 s (AOT module load). These are recorded as structured `first_call_us` fields per result row and excluded from the steady-state samples.

## Regime boundary and call counts

- **Decode: captured M <= 8.** Production rows M in {1, 7, 8}; 6552 of 7272 production calls.
- **Prefill: captured M > 8.** The M=13 row captured under `decode_bs1` is classified prefill by its captured M; 720 of 7272 production calls.

## DECODE regime (M <= 8)

| row (M x 4096) | prod calls | b_wall us | c_wall us | wall sp | b_event us | c_event us | event sp |
|---|---|---|---|---|---|---|---|
| 1 | 5328 | 12.93 | 10.82 | **1.195** | 12.01 | 10.13 | 1.185 |
| 7 | 72 | 13.22 | 10.79 | **1.225** | 12.36 | 10.10 | 1.223 |
| 8 | 1152 | 13.29 | 10.72 | **1.240** | 12.41 | 9.99 | 1.242 |

Equal-weight wall geomean **1.2198x** (event 1.2167x), min 1.195, max 1.240. Bootstrap 95% CI [1.2127, 1.2337] over 10000 resamples (low clears the 1.2x target: True). Within-regime call-weighted wall geomean **1.2028x** (bootstrap 95% CI [1.1933, 1.2277]). Verdict: **GO**.

## PREFILL regime (M > 8)

| row (M x 4096) | prod calls | b_wall us | c_wall us | wall sp | b_event us | c_event us | event sp |
|---|---|---|---|---|---|---|---|
| 13 | 72 | 13.36 | 10.76 | **1.242** | 12.51 | 10.03 | 1.248 |
| 32 | 72 | 13.64 | 10.75 | **1.269** | 12.75 | 9.99 | 1.277 |
| 46 | 72 | 13.97 | 10.78 | **1.296** | 13.04 | 10.13 | 1.287 |
| 181 | 72 | 15.79 | 10.71 | **1.474** | 14.87 | 10.06 | 1.479 |
| 721 | 72 | 41.96 | 22.59 | **1.857** | 40.55 | 21.37 | 1.897 |
| 809 | 72 | 43.12 | 24.15 | **1.786** | 41.80 | 22.92 | 1.824 |
| 1291 | 72 | 68.26 | 37.88 | **1.802** | 65.51 | 35.54 | 1.843 |
| 2251 | 72 | 107.30 | 58.86 | **1.823** | 105.10 | 56.57 | 1.858 |
| 4501 | 72 | 201.47 | 111.49 | **1.807** | 197.04 | 107.20 | 1.838 |
| 8192 | 72 | 363.10 | 197.82 | **1.835** | 355.58 | 191.42 | 1.858 |

Equal-weight wall geomean **1.5984x** (event 1.6176x), min 1.242, max 1.857. Bootstrap 95% CI [1.5896, 1.6026] over 10000 resamples (low clears the 1.2x target: True). Within-regime call-weighted wall geomean **1.5984x** (bootstrap 95% CI [1.5896, 1.6026]). Verdict: **GO**.

## Fallback bucket (synthetic rows)

The captured production grid is 100% contiguous bf16 and takes the mcTriton bucket. These synthetic rows exercise the configured public entry's **baseline-fallback** route under the same timing harness; a fallback row is parity by design (the candidate is the deployed baseline plus the entry guard).

| row | layout | b_wall us | c_wall us | wall speedup |
|---|---|---|---|---|
| 4x4096_strided_bf16 | bfloat16 stride (8192, 1) | 12.96 | 12.98 | **0.998** |
| 4x4096_fp16 | float16 contiguous | 11.82 | 11.87 | **0.996** |


## Correctness summary (`docs/correctness_report.json`)

- 44 pass rows and 4 expected-fail negative probes; `all_ok=True`. Both mutated buffers are verified against the baseline and the independent fp32 oracle; return values are None; input/weight pointers are stable; weight bytes are unchanged; raw outputs are finite; dtype/device/stride/contiguity checks pass.
- Frozen bf16 tolerance atol=7e-2, rtol=2e-2 (never widened).
- Coverage: 24 frozen workload rows (22 captured + 2 synthetic fallback) + edge rows M in {2,38}, eps=1e-5, masked N=6144 (EVEN=False), power-of-two N=2048; exact aliasing at M=1/4/8192; strided fallback; 14 guard negatives; busy-default-stream side-stream proof; public-entry fallback (strided + fp16); monkey-patch rejection; baseline `.so`/version drift assertions; state-pool identity/capacity/overflow; alignment/version/arity/device/weight dispatch tests.
- Expected-fail probes: no-residual-store kernel, rounded-residual-variance variant, allocating-new-buffers variant, and weight-mutation variant; all fail the semantic checks as required.
- Benchmark dispatch: 22 row(s) with launch_path=`cached-run`.
- Benchmark dispatch: 2 row(s) via `baseline-fallback` (no mcTriton specialization).

## A/A check and regression floor (`docs/aa_summary.json`)

- decode: wall geomean 1.0049, min 1.0038, max 1.0060 over 3 production rows.
- prefill: wall geomean 1.0045, min 0.9979, max 1.0138 over 10 production rows.
- Each A/A regime carries a bootstrap 95% CI (decode [0.9977, 1.0142], prefill [1.0013, 1.0099]).
- Floor derived from the common-inner A/A minimum 0.9979 (bootstrap 95% CI [0.9812, 0.9996]) minus margin 0.005 = 0.9929 (capped at 0.99) by `bench/derive_floor.py`: **0.9900** (same transform over the interval: [0.9762, 0.9900]). The floor policy is the A/A-derived value; the interval shows the A/A trial-noise band.

## Promotion

Machine-readable verdict: `docs/verdict.json` (row set match=True, floor 0.9900), exit code 0. Both regimes must be GO for overall promotion. Production integration is a separate Integration PR (not started).

## Reading the numbers

- **Decode (M <= 8): 1.2198x equal-weight, 1.2028x call-weighted.** The candidate side is the configured public entry, so the measured cost includes its contract-class guard (a cheap key build plus one dispatch-cache lookup on repeat calls) and the cached launch. The remaining decode bound is Python dispatch/glue, not kernel math.
- **Decode margin disclosure.** The regime geomean's bootstrap 95% CI [1.2127, 1.2337] clears the 1.2x target. The M=1 row (73.3% of production calls, 81.3% of decode calls; dispatch-bound) has its own 95% CI [1.1837, 1.2227]; its lower bound is below 1.2x, so the regime GO rests on the equal-weight geomean point estimate and its interval, with that row disclosed, not hidden. The call-weighted interval [1.1933, 1.2277] likewise has a lower bound below 1.2x (M=1 carries 73.3% of production calls, 81.3% of decode calls); it is disclosed as the within-regime serving-weighted view, while the verdict gate remains the equal-weight geomean.
- **Prefill (M > 8): 1.5984x equal-weight and call-weighted.** At M=8192 the candidate event is 191.42 us, within a few percent of the measured four-buffer traffic envelope (`docs/envelope.json`: 190.18 us event, 1.412 TB/s); the deployed AOT baseline is far below it (~0.75 TB/s).
- **No row regresses.** The minimum production wall speedup is 1.195, above the A/A-derived floor 0.9900. The row-set gate pins the full 13-row/7272-call production set and rejects a pruned run.
- **Regime verdicts:** decode **GO** and prefill **GO**. The prior aggregate-headline framing is retired; these two verdicts are the result.

