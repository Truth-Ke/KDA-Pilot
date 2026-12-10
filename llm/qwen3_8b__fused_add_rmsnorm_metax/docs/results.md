# Results — qwen3_8b__fused_add_rmsnorm_metax

**Per-regime verdicts (1.2x target per regime, equal-weight within a regime).**
Decode (M <= 8): **GO** — equal-weight wall geomean **1.2311x**, call-weighted 1.2104x, 3 production rows / 6552 calls (90.1%). Prefill (M > 8): **GO** — equal-weight wall geomean **1.5964x**, call-weighted 1.5964x, 10 production rows / 720 calls (9.9%). There is no cross-regime headline number.

## Run conditions

- MetaX C500, physical GPU **6** (UUID `GPU-e10795df-ae93-e389-eb71-d7d9026d7d13`), idle before (util 0.0%, 864.0 MiB, no foreign processes) and after (see the summary event / `docs/bench_run_clean.log`).
- torch 2.10.0+metax3.10.1.3, mcTriton 3.6.0+metax3.10.1.3torch2.10, MACA 3.10.1.11, sgl_kernel 0.4.6.post1, flashinfer 0.2.6+metax3.10.1.3torch2.10.
- Baseline: deployed `sgl_kernel.fused_add_rmsnorm` -> flashinfer custom op -> AOT `/opt/conda/lib/python3.12/site-packages/flashinfer/data/aot/norm/norm.so` (binary/API baseline, sha256 `5b59e5aff217449c...`).
- Candidate: mcTriton one-program-per-row, fp32 accumulation, cached `CompiledKernel.run` dispatch with raw-stream lookup and a hardened guard; num_warps = 2 for 384 <= M < 1024 else 4.
- Harness: shared template + MetaX gates + common inner-iteration count (both sides max of calibrated counts) + in-place fresh-state prepare hooks; the configured public entry (guarded dispatch included) timed on the candidate side; 7 trials, 10 warmups, isolated spawn worker per workload, A/B order alternated.
- Provenance: git commit `aa33422b8c73ffaefece7accd97683718d3c27eb` measured from the clean checkout (dirty=False, status=''); candidate source sha256 `5a7f59853e56e780...`, workloads sha256 `060dd2628ed32158...`, harness sha256 recorded; formal run `bench/results.jsonl`, log `docs/bench_run_clean.log`.

## Regime boundary and call counts

- **Decode: captured M <= 8.** Production rows M in {1, 7, 8}; 6552 of 7272 production calls.
- **Prefill: captured M > 8.** The M=13 row captured under `decode_bs1` is classified prefill by its captured M; 720 of 7272 production calls.

## DECODE regime (M <= 8)

| row (M x 4096) | prod calls | b_wall us | c_wall us | wall sp | b_event us | c_event us | event sp |
|---|---|---|---|---|---|---|---|
| 1 | 5328 | 12.80 | 10.67 | **1.200** | 11.91 | 9.97 | 1.195 |
| 7 | 72 | 13.12 | 10.62 | **1.235** | 12.27 | 9.91 | 1.237 |
| 8 | 1152 | 13.29 | 10.56 | **1.259** | 12.34 | 9.75 | 1.266 |

Equal-weight wall geomean **1.2311x** (event 1.2324x), min 1.200, max 1.259. Within-regime call-weighted wall geomean **1.2104x**. Verdict: **GO**.

## PREFILL regime (M > 8)

| row (M x 4096) | prod calls | b_wall us | c_wall us | wall sp | b_event us | c_event us | event sp |
|---|---|---|---|---|---|---|---|
| 13 | 72 | 13.24 | 10.62 | **1.247** | 12.43 | 9.88 | 1.258 |
| 32 | 72 | 13.55 | 10.84 | **1.250** | 12.67 | 10.13 | 1.250 |
| 46 | 72 | 13.88 | 10.66 | **1.303** | 12.96 | 9.96 | 1.301 |
| 181 | 72 | 15.74 | 10.67 | **1.475** | 14.79 | 9.99 | 1.481 |
| 721 | 72 | 42.04 | 22.87 | **1.838** | 40.35 | 21.28 | 1.896 |
| 809 | 72 | 43.13 | 24.02 | **1.795** | 41.88 | 22.77 | 1.839 |
| 1291 | 72 | 67.57 | 37.85 | **1.785** | 65.38 | 35.51 | 1.841 |
| 2251 | 72 | 107.15 | 58.97 | **1.817** | 104.94 | 56.54 | 1.856 |
| 4501 | 72 | 202.17 | 110.83 | **1.824** | 197.09 | 107.12 | 1.840 |
| 8192 | 72 | 363.38 | 197.62 | **1.839** | 355.62 | 191.17 | 1.860 |

Equal-weight wall geomean **1.5964x** (event 1.6189x), min 1.247, max 1.839. Within-regime call-weighted wall geomean **1.5964x**. Verdict: **GO**.

## Correctness summary (`docs/correctness_report.json`)

- 40 pass rows and 3 expected-fail negative probes; `all_ok=True`. Both mutated buffers are verified against the baseline and the independent fp32 oracle; return values are None; input/weight pointers are stable; weight bytes are unchanged; raw outputs are finite; dtype/device/stride/contiguity checks pass.
- Frozen bf16 tolerance atol=7e-2, rtol=2e-2 (never widened).
- Coverage: 22 frozen captured rows + edge rows M in {2,38}, eps=1e-5, masked N=6144 (EVEN=False), power-of-two N=2048; exact aliasing at M=1/4/8192; strided fallback; 13 guard negatives; busy-default-stream side-stream proof; public-entry fallback (strided + fp16); baseline `.so`/version drift assertions; state-pool identity/capacity/overflow; alignment/version/arity/device/weight dispatch tests.
- Expected-fail probes: no-residual-store kernel, rounded-residual-variance variant, and allocating-new-buffers variant; all three correctly fail the semantic checks.
- Candidate metadata at the last compiled specialization: `{'captured_m': 3, 'hidden': 4096, 'device': 0, 'num_warps': 4, 'block': 4096, 'even': True, 'launch_path': 'kernel-grid', 'n_regs': 79, 'n_spills': 0, 'triton_version': '3.6.0'}`.

## A/A check and regression floor (`docs/aa_summary.json`)

- decode: wall geomean 1.0073, min 1.0048, max 1.0108 over 3 production rows.
- prefill: wall geomean 1.0061, min 0.9986, max 1.0114 over 10 production rows.
- Floor derived from the common-inner A/A minimum 0.9986 minus margin 0.005 = 0.9936, then capped at 0.99 by `bench/derive_floor.py`: **0.9900**.

## Promotion

Machine-readable verdict: `docs/verdict.json` (row set match=True, floor 0.99), exit code 0. Both regimes must be GO for overall promotion. Production integration is a separate Integration PR (not started).

## Reading the numbers

- **Decode (M <= 8): 1.2311x equal-weight, 1.2104x call-weighted.** The candidate side is the configured public entry, so the measured cost includes its contract-class guard (a cheap key build plus one dispatch-cache lookup on repeat calls) and the cached launch. The remaining decode bound is Python dispatch/glue, not kernel math.
- **Prefill (M > 8): 1.5964x equal-weight and call-weighted.** At M=8192 the candidate event is 191.17 us, within a few percent of the measured four-buffer traffic envelope (`docs/envelope.json`: 190.66 us event, 1.408 TB/s); the deployed AOT baseline is far below it (~0.75 TB/s).
- **No row regresses.** The minimum production wall speedup is 1.200, above the A/A-derived floor 0.99. The row-set gate pins the full 13-row/7272-call production set and rejects a pruned run.
- **Regime verdicts:** decode **GO** and prefill **GO**. The prior aggregate-headline framing is retired; these two verdicts are the result.

