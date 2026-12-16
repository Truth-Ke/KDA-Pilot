# Run log — qwen3_8b__rmsnorm_metax, physical GPU 7

## Identity and idle state

| Item | Value |
| --- | --- |
| Host / container | `10.201.6.8` / `kezengxiang_sglang` |
| Physical GPU | **7** (`CUDA_VISIBLE_DEVICES=7 MACA_VISIBLE_DEVICES=7 REMOTE_GPU_ID=7`) |
| PCI bus id | `0000:3c:00.0` |
| UUID | `GPU-ac5d20bd-6443-f1fe-94cf-60ef8c9d5b72` |
| Chip / driver | MetaX C500, MACA 3.10.1.11, KMD 2.15.9, BIOS 1.25.1.0 |
| Idle before benchmark | util 0%, 865 / 65536 MiB, no compute processes |
| Idle after benchmark | util 0%, 1121 / 65536 MiB, no foreign compute processes |
| Idle before correctness / A/A | same card, re-checked by `metax_gate` at each stage |

All stages (probe, correctness, benchmark, A/A) ran on this one card, one
process at a time. No other worker used GPU 7 during the run; `mx-smi` showed
only this task's process (and, for the after-check snapshot, the benchmark's
own PID, which the gate excludes).

## Timeline (2026-12-10, container time)

| Stage | Artifact | Result |
| --- | --- | --- |
| Deployed-chain probe | `tests/probe_deployed.py`, log `docs/probe_deployed.log` | chain + AOT `.so` confirmed; stream/launch facts measured |
| Correctness (frozen 22 rows) | `docs/correctness_report.json` | 22/22 PASS |
| Kernel tuning round 1 | `docs/tune1_candidates.log` | num_warps sweep; nw=4 best at large M |
| Kernel tuning round 2 | `docs/tune2.log` | persistent/chunked/rows2 rejected; copy ceiling measured |
| Alignment probe | `docs/probe4.log` | alignment-agnostic build 2x slower; deployed baseline faults on misaligned input |
| Correctness + edge grid | `docs/correctness_report.json` | 22 frozen + edge grid PASS |
| Benchmark | `bench/results.jsonl` | 22/22 PASS, wall geomean 1.2459 |
| A/A (baseline both sides) | `bench/results_aa.jsonl` | noise floor (below) |
| Summarizer | `docs/verdict.json` | see verdict |

## A/A noise check (KDA_AA=1, baseline on both sides)

The A/A run uses the identical harness, seeds and timing slots, with the
deployed baseline routed to both sides. Any speedup away from 1.0 is pure
measurement noise on this chip.

| metric | value |
| --- | --- |
| production rows | 13 |
| wall geomean | 1.0095 |
| wall min / max | 0.9666 / 1.0457 |
| event geomean | 1.0101 |
| event min / max | 0.9617 / 1.0452 |
| all-22-row wall min | 0.9628 |

Identical code therefore reads as low as **0.967** on a production row of this
chip, and the geomean itself drifts by +1%. Regression floor used by
`bench/summarize_results.py`: **0.96**, set just below the measured A/A minimum
(0.9666) and consistent with the platform probe's recommendation. It was not
copied from a B200 task, and the worst real production row in the candidate run
is 1.074 — an order of magnitude of margin away from the floor.

## JIT / cold start

The formal benchmark excludes JIT: each isolated worker's first call compiles
or loads the kernel from the Triton disk cache before warmup. Cold start was
measured separately in a fresh process with a task-local empty
`TRITON_CACHE_DIR`:

- first `rmsnorm_candidate` call (compile + module load + launch): **2.657 s**
  (fresh task-local `TRITON_CACHE_DIR`, physical GPU 7)
- warm steady state (2000 back-to-back calls, wall incl. amortized sync):
  **8.95 µs/call**

For comparison, the Triton disk cache warm path in the benchmark workers
compiles nothing; the first call per worker is a cache load.

No autotune is used (`TRITON_ENABLE_PERSISTENT_AUTOTUNE_CONFIGS` unset), so
there is no autotune artifact to keep task-local.

## Per-call cost decomposition (event / wall µs, 7 trials, one process)

`tests/decompose.py`, physical GPU 7, `bench_call` identical to the benchmark:

| call | M=1 event | M=1 wall | M=8 event | M=8 wall |
| --- | ---: | ---: | ---: | ---: |
| bare cached `CompiledKernel.run` | 7.114 | 7.683 | 6.992 | 7.901 |
| `solution.rmsnorm_candidate` | 8.866 | 9.443 | 8.760 | 9.663 |
| `adapter.call_candidate` (benchmark path) | 9.009 | 9.592 | 8.853 | 9.758 |
| `adapter.call_baseline` (benchmark path) | 9.379 | 10.290 | 9.467 | 10.397 |

Derived for M=1: contract guard ≈ **1.76 µs** (candidate − bare), adapter frame
≈ **0.15 µs**, harness ratio 10.290 / 9.592 = **1.073x** — the same ratio the
formal benchmark reports (1.074x). A guard-free candidate would be ≈ 7.8 µs
(≈1.31x), so the residual decode gap is the per-call Python contract
validation plus the ~7.7 µs floor of this Triton build's C launcher.

## Commands actually run

```bash
# container, cwd=/tmp/kda-metax/tasks/qwen3_8b__rmsnorm_metax
export PATH=/opt/conda/bin:$PATH
export CUDA_VISIBLE_DEVICES=7 MACA_VISIBLE_DEVICES=7 REMOTE_GPU_ID=7

/opt/conda/bin/python tests/probe_deployed.py
/opt/conda/bin/python bench/correctness.py --device cuda:0 --json docs/correctness_report.json
/opt/conda/bin/python bench/benchmark.py --device cuda:0            # -> bench/results.jsonl
KDA_AA=1 /opt/conda/bin/python bench/benchmark.py --device cuda:0 --out bench/results_aa.jsonl
/opt/conda/bin/python bench/summarize_results.py --self-test
/opt/conda/bin/python bench/summarize_results.py --floor <A/A floor> --json docs/verdict.json
```

## Notes on rejected measurement data

A previous session's artifacts for this task were found in the remote task
directory. They were produced on physical GPUs 3 and 4 while foreign `python`
processes were present, and none of those runs reached its summary record
(`bench/run1.log` ends with `GPU 3 not idle at end: compute processes present`).
They are preserved under `docs/prior_run/` in the remote task working copy
for audit but are **not** used as evidence anywhere in this report.
