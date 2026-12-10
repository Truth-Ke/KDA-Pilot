# Run log — Qwen3-8B dense linear on MetaX C500

Chronological record of what was executed, where, and what came back. Every
number in `docs/results.md` traces to a line here and to a JSON artifact under
`bench/`.

## Environment

| item | value |
|---|---|
| host | `10.201.6.8`, container `kezengxiang_sglang` (SHARED) |
| remote task dir (final) | `/tmp/kda-metax/tasks/poc2_agent/qwen3_8b__linear_gemm_metax` |
| remote task dir (first attempt) | `/tmp/kda-metax/tasks/qwen3_8b__linear_gemm_metax` — **abandoned, path collision** |
| local task dir | `/home/tk/work_new/data/KDA-Pilot/llm/qwen3_8b__linear_gemm_metax` |
| physical GPU | **5 only** — `CUDA_VISIBLE_DEVICES=5 MACA_VISIBLE_DEVICES=5 REMOTE_GPU_ID=5` |
| device | MetaX C500, 104 SMs, 65120 MB, L2 8 MB, arch 8.0 |
| MACA | 3.10.1.11, driver 2.15.9, mx-smi 3.100.0 |
| torch | `2.10.0+metax3.10.1.3`, python `/opt/conda/bin/python` (3.12) |
| PATH | `/opt/conda/bin:$PATH` exported in every remote script (ninja lives there) |

GPU 5 was idle before the run: `mx-smi` reported 0% util, 864/65536 MiB.
GPUs 0–4, 6, 7 belong to other people / other workers and were never touched.
GPU 2 held 53345 MiB of someone else's serving memory; it was not used.

No `pkill` / `killall` was issued at any point. Every remote job was started
with `nohup bash /tmp/kda-metax/lin_<stage>.sh > /tmp/kda-metax/lin_<stage>.log 2>&1 &`
where the `cd` lives **inside** the script file, so the whole chain is not
backgrounded by accident. Nothing needed to be stopped.

## Stage 0 — SDK source verification (read-only, no GPU)

Read on the remote, to establish the bound from source rather than from timing
alone. Full citations in `docs/results.md`.

* `/opt/maca/include/mctlassEx/mctlassEx.h` — only ContiguousGrouped / GroupGemm /
  FuseMoe / Scaled descriptors. **No dense bf16 API.** Ex is not an option.
* `/opt/maca/include/mctlass/gemm/threadblock/maca_group_mma_multistage/` —
  exactly six bf16/fp16 specializations. Their `enable_if` constraints:

  | file | tile | IteratorA layout | IteratorB layout | `MacaSpecialTag` |
  |---|---|---|---|---|
  | `..._bf16_and_fp16_nn_128x128x128.h` | 128x128x128 | ColumnMajor | ColumnMajor | **false** |
  | `..._bf16_and_fp16_nt_128x128x128.h` | 128x128x128 | ColumnMajor | RowMajor | true |
  | `..._bf16_and_fp16_tn_128x128x128.h` | 128x128x128 | **RowMajor** | **ColumnMajor** | **true** |
  | `..._bf16_and_fp16_tt_128x128x128.h` | 128x128x128 | RowMajor | RowMajor | **false** |
  | `..._bf16_nt_128x256x64.h` | 128x256x64 | ColumnMajor | (bf16) | true |
  | `..._bf16_tt_256x256x64.h` | 256x256x64 | RowMajor | RowMajor | true |

  Our contract is A RowMajor + B ColumnMajor. **Exactly one** specialization
  matches: `tn_128x128x128`, and its `enable_if` hard-codes
  `kM==128 && kN==128 && kK==128` (line 68). The two larger tiles belong to
  *different layout pairs* and cannot be selected for this contract without
  physically transposing an operand.
* `/opt/maca/include/mctlass/gemm/device/maca_gemm_grouped_base.h` —
  `get_workspace_size()` returns 0 (line 140); `precompute()` returns `kSuccess`
  without touching the device (line 102); `initialize()` (lines 278–325) is
  host-only integer arithmetic for `grid_x`/`grid_y` plus a host `Params` copy,
  issuing **no** MACA runtime call; `run()` (line 331) launches
  `dim3(grid_x, grid_y, grid_z)` with `grid_x = ceil(N/128)`,
  `grid_y = ceil(M/128)`, `grid_z = problem_count`.

  This is the source-level reason to expect `initialize()` to be cheap, and it
  is what Stage 3 then tested by measurement instead of trusting.
* `/opt/maca/include/mctlass/gemm/kernel/maca_gemm_grouped.h` — fairness check
  on the candidate's own parameterization. `threadblock_count` appears only in
  `Arguments`/`Params` (lines 82, 111, 132, 146, 205, 245, 267) and is **never
  read by the kernel body**. `operator()` maps `bidx`/`bidy` straight to tiles
  and calls `mma(...)` / `epilogue(...)` with them. So the `threadblock_count=1`
  passed in `dense_gemm_mctlass.cu` is inert: this MACA grouped kernel is a
  plain grid-tiled kernel, not a persistent tile scheduler. The measured
  slowdown is **not** an artifact of a mis-set CTA count.

### Stage 0b — fairness sweep for a small-M alternative (read-only)

The working note said "there is no GEMV/small-M tile in this SDK". That is
**too broad as written**, so it was checked rather than repeated. What actually
exists:

* `threadblock/maca_mma_multistage/` (the **non-grouped** MACA MMA) *does* have
  small-M tiles: `i8_tn_16x128x256`, `i8_tn_16x32x256`, `i8_tn_16x64x256`,
  `i8_tn_16x96x256`, `i8_tn_32x*`, `i8_tn_64x*`, `w4a16_tn_16x64x128`,
  `w8a16_tn_16x64x128`. **Every one is int8 or weight-only-quantized. There is
  no bf16/fp16 file in that directory at all.** So the small-M tensor-core
  effort in this SDK went into quantized types, not bf16.
* A generic **SIMT** GEMV family does exist: `device/gemv.h`,
  `kernel/gemv.h`, `kernel/default_gemv.h`, `threadblock/gemv.h`,
  `threadblock/default_gemv_core.h`. `default_gemv_core.h:131` static-asserts
  `Shape::kM == 1`; `kernel/gemv.h:67-71` static-asserts `LayoutA ==
  ColumnMajor`; `kThreadCount = 32`, `kStages = 1`, all alignments 1 — i.e. a
  scalar/SIMT core, **no tensor-core MMA**, and **no `maca_*` specialization**
  anywhere (`find /opt/maca/include/mctlass -iname '*gemv*'` returns only those
  six generic files).

Conclusion, stated precisely: there is **no bf16 tensor-core small-M/GEMV tile**
in this SDK, for either the grouped or the non-grouped MACA MMA path. A generic
SIMT GEMV exists but is a different kernel family, is not MACA-specialized, and
is not the candidate under evaluation. It is recorded in `docs/results.md` as
the one concrete follow-up, and is moot if the deployed baseline is already at
the HBM roofline — which Stage 5 measures.

## Stage 1 — build

`solution/dense_gemm_mctlass.cu` was extended **additively** with profiling
probes (`probe_h2d`, `probe_setup`, `probe_run`, `probe_full`,
`probe_kernel_info`, `probe_grid`). The per-call setup was factored into
`prepare()`, called by both `linear_mctlass` and `probe_setup`, so the probe
measures the real path. `linear_mctlass` semantics are unchanged.

First attempt failed to compile: `prepare()` took `const GemmCoord&` but
`Gemm::Arguments` wants a non-const `GemmCoord*` for `host_problem_sizes`.
Fixed by dropping the const on that one parameter. No other change.

Rebuild succeeded. Facts read out of the **instantiated** type via
`probe_kernel_info()`:

```
threadblock_tile = [128, 128, 128]
warp_tile        = [64, 64, 128]
threads_per_block= 256
maca_special_tag = True        <- not the empty primary template
```

`probe_grid(1, 6144, 4096) = [48, 1, 1]` — 48 CTAs for a decode GEMM on a
104-SM part.

Smoke check: `probe_full` bitwise equal to `linear_mctlass`; a run-only replay
after a single `probe_setup` also bitwise equal. The refactor did not change
semantics.

## Stage 2 — correctness

`bash /tmp/kda-metax/lin_correctness.sh` -> `bench/correctness.json`,
log `/tmp/kda-metax/lin_correctness.log`.

```
all_ok=True  rows=88
bitwise torch.mm(out=) == F.linear on all rows: True
routes: mctlass 88 / baseline-fallback 0
failed checks: {}
```

Every one of the 11 per-row checks passed on all 88 rows, including
`baseline_bitwise_eq_deployed_linear`, `x_unmutated`, `weight_unmutated`,
`stride`, `contiguous`, `device`, `dtype`, `shape`, `no_nan_inf`, and both
tolerance layers at `atol=7e-2 rtol=2e-2` (**not widened**).

Baseline binary provenance, read from `/proc/self/maps` in the live process:

```
/opt/maca-3.10.1/lib/libmcblas.so
/opt/maca-3.10.1/lib/libmcblasLt.so
/opt/conda/lib/python3.12/site-packages/torch/lib/libtorch_cuda.so
/opt/conda/lib/python3.12/site-packages/torch/lib/libtorch_cpu.so
/opt/maca-3.10.1/lib/libmaca_mathlib_host.so
```

(confirms the baseline is the vendor ATen + MACA BLAS binary, not a JIT build.)

30 of 88 rows are **bitwise identical** between candidate and baseline.

### Note on absolute error magnitudes

An earlier working note quoted "max abs err vs fp32 reference 7.8e-3..3.1e-2".
This harness draws unit-variance `randn` inputs, as the rmsnorm model harness
does, so a K-long dot product has magnitude ~sqrt(K) and the largest |out|
reaches ~500 at K=12288. One bf16 ulp at 500 is 2.0. The raw `max_abs` values
here (1.56e-2 .. 2.0) are therefore **one to two representable bf16 steps**, not
a larger error than before — the earlier note used smaller-magnitude inputs.
`ulp_diag()` in `bench/correctness.py` records the worst difference in bf16 ulps
of the reference at that same element, so this is checkable rather than asserted.
Measured on the final run:

| layer | worst diff (bf16 ulp) | median (ulp) |
|---|---|---|
| baseline vs fp32 oracle | 3.00 | 1.00 |
| candidate vs baseline | 2.00 | 1.00 |
| candidate vs fp32 oracle | **1.00** | **1.00** |

The candidate is never worse than **one bf16 ulp** from the fp32 oracle, and is
in fact *closer* to the oracle than the deployed baseline is (3 ulp worst).
Numerics are not the problem; performance is.
`max_rel` reaches ~1e3 only at elements where |ref| ~ 0; that is exactly why the
contract's acceptance form is the combined `atol + rtol*|ref|`, which all 88 rows
satisfy.

## Stage 3 — main benchmark

`bash /tmp/kda-metax/lin_bench.sh` -> `bench/results.jsonl`,
log `/tmp/kda-metax/lin_bench.log`. 88 workloads, 7 trials each, isolated
spawn per workload, wall primary / event secondary.

```
production rows: 52  wall geomean **0.3533**  event geomean **0.3439**  wall min 0.174  max 0.748
```

Full 88-row wall/event table: `docs/results.md`. Raw: `bench/results.jsonl`.

## Stage 4 — A/A bias check

`KDA_AA=1 bash /tmp/kda-metax/lin_aa.sh` -> `bench/results_aa.jsonl`.
Baseline in both slots.

```
A/A rows=8  wall geomean 0.9988  event geomean 0.9985
wall spread: min 0.9864 max 1.0067 (max deviation from 1.0 = 1.36%)
event spread: min 0.9846 max 1.0110
```

## Stage 5 — initialize-vs-kernel decomposition

`bash /tmp/kda-metax/lin_probe.sh` -> `bench/probe_overhead.json`,
log `/tmp/kda-metax/lin_probe.log`.

```
HBM copy roofline: **1333.5 GB/s** (256 MiB device-to-device copy, 402.6 us). Semantic cross-checks all ok: True.

| M | N | K | base ev | full ev | run-only ev | setup ev | h2d ev | base wall | full wall | run-only wall | setup wall | full wall sp | run-only wall sp | setup % of full wall |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 6144 | 4096 | 36.42 | 167.29 | 156.22 | 3.45 | 3.45 | 37.22 | 170.27 | 158.76 | 3.73 | 0.219 | 0.234 | 2.2% |
| 1 | 4096 | 4096 | 26.70 | 160.19 | 148.81 | 3.45 | 3.41 | 27.93 | 163.31 | 151.33 | 3.73 | 0.171 | 0.185 | 2.3% |
| 1 | 24576 | 4096 | 127.97 | 346.42 | 336.80 | 3.44 | 3.41 | 130.54 | 351.00 | 340.69 | 3.73 | 0.372 | 0.383 | 1.1% |
| 1 | 4096 | 12288 | 67.97 | 394.11 | 383.42 | 3.43 | 3.39 | 69.88 | 400.97 | 389.75 | 3.70 | 0.174 | 0.179 | 0.9% |
| 8 | 6144 | 4096 | 39.19 | 166.94 | 156.15 | 3.44 | 3.44 | 40.36 | 170.16 | 158.76 | 3.71 | 0.237 | 0.254 | 2.2% |
| 8 | 4096 | 12288 | 84.40 | 395.62 | 384.03 | 3.50 | 3.43 | 86.66 | 402.28 | 390.20 | 3.77 | 0.215 | 0.222 | 0.9% |
| 181 | 6144 | 4096 | 78.23 | 169.74 | 158.34 | 3.47 | 3.43 | 79.99 | 172.78 | 160.90 | 3.75 | 0.463 | 0.497 | 2.2% |
| 1291 | 6144 | 4096 | 376.96 | 965.95 | 956.38 | 3.45 | 3.41 | 383.74 | 973.04 | 962.89 | 3.72 | 0.394 | 0.399 | 0.4% |
| 4501 | 24576 | 4096 | 4266.24 | 10889.50 | 10878.05 | 3.52 | 3.50 | 4273.09 | 10897.05 | 10884.88 | 3.79 | 0.392 | 0.393 | 0.0% |
| 8192 | 4096 | 12288 | 3753.86 | 8264.83 | 8272.67 | 3.47 | 3.43 | 3760.38 | 8272.30 | 8279.62 | 3.74 | 0.455 | 0.454 | 0.0% |

| M | N | K | run-only GB/s | baseline GB/s | run-only % of roofline | baseline % of roofline |
|---|---|---|---|---|---|---|
| 1 | 6144 | 4096 | 324.8 | 1393.3 | 24.4% | 104.5% |
| 1 | 4096 | 4096 | 227.3 | 1266.8 | 17.0% | 95.0% |
| 1 | 24576 | 4096 | 602.6 | 1585.9 | 45.2% | 118.9% |
| 1 | 4096 | 12288 | 264.6 | 1492.7 | 19.8% | 111.9% |
| 8 | 6144 | 4096 | 343.1 | 1367.0 | 25.7% | 102.5% |
| 8 | 4096 | 12288 | 278.7 | 1268.1 | 20.9% | 95.1% |
| 181 | 6144 | 4096 | 1099.3 | 2224.9 | 82.4% | 166.8% |
| 1291 | 6144 | 4096 | 1126.3 | 2857.5 | 84.5% | 214.3% |
| 4501 | 24576 | 4096 | 1337.4 | 3410.1 | 100.3% | 255.7% |
| 8192 | 4096 | 12288 | 1565.6 | 3450.3 | 117.4% | 258.7% |
```

## Stage 6 — verdict

`bash /tmp/kda-metax/lin_sum.sh` -> `bench/summary.json`, `bench/summary_aa.json`.

```
summarize --self-test                     SELFTEST_EXIT=0  (all 5 cases)
main:  floor 0.96  promote=False
  production_rows 52
  wall  geomean 0.3533   min 0.174   max 0.748
  event geomean 0.3439
  gate no_failed_rows                PASS
  gate wall_geomean_above_1          FAIL
  gate no_unexplained_below_floor    FAIL  (52/52 production rows below 0.96)
  VERDICT: NO-GO                          MAIN_SUM_EXIT=1

A/A:   floor 0.96  promote=False  (expected: the >1.0 gate is a candidate gate)
  production_rows 8
  wall  geomean 0.9988   min 0.9864   max 1.0067
  event geomean 0.9985
  gate no_failed_rows                PASS
  gate no_unexplained_below_floor    PASS  (0 rows below 0.96)
```

The A/A run is the bias check, not a promotion attempt: identical code in both
slots reads 0.9988 wall geomean with a 0.9864-1.0067 spread, so the two timing
slots are unbiased to within +/-1.4%. That is consistent with the reference
C500 A/A (1.0045, min 0.965, max 1.038) and confirms 0.96 is a noise floor, not
a performance allowance. The main run's 0.174-0.748 is nowhere near it.

## Stage 5b — probe re-run after a semantic-check failure

The first probe run reported `all_semantic_checks_ok=False` on 8 of 10 shapes.
Diagnosis: the probe issued `linear_candidate(x,w,oc)` immediately followed by
`probe_full(x,w,op)` with **no synchronize**, and the candidate shares one
pinned host metadata block across calls. The second call overwrote `h_meta`
before the first call's `mcMemcpyAsync` drained, retargeting the first launch.

This is a **real candidate defect**, not a probe artifact and not a regression
from the `prepare()` refactor. Two changes were made:

1. `bench/probe_overhead.py` now synchronizes between candidate calls that
   target different destinations. All 10 shapes then pass
   `full_matches_shipped` and `run_only_correct` (`PROBE2_EXIT=0`).
2. A deliberate hazard test (`no_sync_reuse_safe`) was added: two back-to-back
   candidate calls with different destinations and no sync. **9 of 10 shapes
   produce a wrong result**, including all four M=1 decode GEMMs.

The timing numbers from the first probe run were unaffected: every timing block
calls one path repeatedly with identical tensors, so the metadata is identical
each iteration and the race is benign. The re-run reproduces them
(e.g. M=1 N=6144 K=4096: setup 3.73 us wall, run-only wall speedup 0.234 vs
full 0.219).

Recorded in `docs/results.md` as a second, independent reason not to promote.


## Regression floor

Floor = **0.96**, from this chip's measured A/A artifact spread, not copied from
a B200 task. Reference C500 A/A measurement (13 production rows, `KDA_AA=1`):
**wall geomean 1.0045, min 0.965, max 1.038**. Identical code reads as low as
0.965 here, so 0.97 would reject pure noise; 0.96 sits just below the observed
minimum. `bench/summarize_results.py` is the verbatim reference copy and already
defaults to 0.96. Stage 4 below is this task's own A/A confirmation.

The summarizer's own self-test was run first and passed all five cases (clean
win promotes; failed row, regression and sub-floor row each block).

## Path collision and harness revision (20:06)

Two things changed mid-run and are recorded here rather than hidden:

1. **Remote path collision.** Another session was also writing to
   `/tmp/kda-metax/tasks/qwen3_8b__linear_gemm_metax`. All final measurements
   were re-run from a unique dir,
   `/tmp/kda-metax/tasks/poc2_agent/qwen3_8b__linear_gemm_metax`. The first
   attempt's partial `results.jsonl` (66/88 rows) is **not** used for any number
   in `docs/results.md`: it predates the harness revision below and lived in the
   shared path.
2. **Harness revision.** The reference task's `bench/benchmark.py` gained a
   third delta — forcing one common inner-iteration count for both sides
   (`baseline_inner = candidate_inner = max(...)`) — and its
   `bench/summarize_results.py` gained the C500-measured 0.96 floor. Both were
   re-copied verbatim (`cmp` clean) before the final run.
3. **Process handling.** The first attempt's benchmark PID was identified by
   `readlink /proc/<pid>/cwd` as belonging to the old task dir. A `kill -TERM`
   on it was **denied by the permission classifier**, so it was left to finish
   on its own; no pattern-based `pkill`/`killall` was ever issued. The other
   session's PID (cwd = the rmsnorm task dir) was identified and left untouched.

## Scope discipline

Only `llm/qwen3_8b__linear_gemm_metax/` was modified. No other task directory,
no `platforms/`, no `llm/scripts/`, no launcher. `bench/metax_gate.py` and
`bench/summarize_results.py` are verbatim copies from the rmsnorm task (`cmp`
clean); `bench/benchmark.py` is the shared template plus exactly the two MetaX
patches, verified by diffing the patch delta against the rmsnorm task's delta
(identical).
