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
of the reference at that same element so this is checkable rather than asserted.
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

<!-- AA_RESULTS -->

## Stage 5 — initialize-vs-kernel decomposition

`bash /tmp/kda-metax/lin_probe.sh` -> `bench/probe_overhead.json`,
log `/tmp/kda-metax/lin_probe.log`.

<!-- PROBE_RESULTS -->

## Stage 6 — verdict

`bash /tmp/kda-metax/lin_sum.sh` -> `bench/summary.json`, `bench/summary_aa.json`.

<!-- SUMMARY_RESULTS -->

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
