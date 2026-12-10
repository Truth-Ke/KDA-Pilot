# Benchmark method — Qwen3-8B dense linear on MetaX C500

## Files and where they came from

| file | provenance |
|---|---|
| `bench/benchmark.py` | verbatim copy of `llm/qwen3_8b__rmsnorm_metax/bench/benchmark.py`, which is `llm/docs/standalone_llm_benchmark_template.py` + the two MetaX patches **plus the common-inner-iteration rule** (below). `cmp` clean against the reference. |
| `bench/metax_gate.py` | verbatim copy of `llm/qwen3_8b__rmsnorm_metax/bench/metax_gate.py` (`cmp` clean). |
| `bench/summarize_results.py` | verbatim copy of `llm/qwen3_8b__rmsnorm_metax/bench/summarize_results.py` (`cmp` clean). Carries the C500-measured floor default **0.96**. |
| `bench/adapter.py` | task-local, written against the template's required adapter API. |
| `bench/correctness.py` | task-local, structure mirrored on the rmsnorm two-layer harness. |
| `bench/probe_overhead.py` | task-local extra: the initialize-vs-kernel decomposition. |
| `baseline/deployed_linear.py` | task-local binary/API baseline adapter. |
| `solution/linear_mctlass.py` | task-local thin wrapper over `solution/build.py`. |
| `solution/dense_gemm_mctlass.cu` | pre-existing candidate, **extended additively** with profiling probes. `linear_mctlass` semantics unchanged; the per-call setup was factored into `prepare()` which both the production entry point and `probe_setup()` call, so the probe measures the real path rather than a re-implementation. |

Nothing outside `llm/qwen3_8b__linear_gemm_metax/` was modified. No launcher,
no `platforms/`, no `llm/scripts/`, no other task directory.

## The two patches to the template

**Patch 1 — device-information provenance (`_smi_tool` / `_nvidia_smi`).**
MACA exposes `torch.cuda.*` through the MetaX PyTorch port, so the CUDA-event
timer needs no change. Only the NVIDIA device-information call does. The patch
adds `_smi_tool()`, which returns `mx-smi` when
`torch.cuda.get_device_name()` contains `MetaX` and `nvidia-smi` otherwise, and
rewrites `_nvidia_smi()` to invoke the chosen tool (bare `mx-smi`, no
`--query-gpu` flags, timeout raised 5 s -> 10 s). The provenance keys are renamed
`nvidia_smi_before/after` -> `device_smi_before/after`, plus a new `smi_tool`.

**Patch 2 — `metax_gate` wiring.** Four insertion points:
* `sys.path.insert` + `import metax_gate` next to the other bench-local imports.
* `_worker_main()` calls `metax_gate.assert_no_banned_imports()` before running
  the workload, so a measurement process that loaded sglang is rejected.
* `main()` calls `assert_device_identity()` and `assert_idle(id, "start")`
  before any timing, records `physical_gpu_id` / `idle_before` in provenance,
  and `assert_idle(id, "end")` in the summary.
* `_poison_self_test()` — proves the comparator can actually fail. It fills a
  buffer with NaN, does **not** launch, and requires `_default_compare` to
  reject it. A comparator that cannot fail is not a gate.

**Patch 3 — common inner-iteration count (MetaX rule, plan section 10.1).**
The shared template calibrates each side independently, which lets the faster
side run a shorter timing window. The reference task now forces one common
count for both sides immediately after calibration:

```python
baseline_inner = candidate_inner = max(baseline_inner, candidate_inner)
```

Taking the max keeps the faster side's window at least as long as the slower
side's, so both are measured under the same conditions. This matters here:
the baseline is 2–6x faster than the candidate, so independent calibration
would have given the baseline a much shorter window.

Apart from these three deltas, timing, A/B ordering, poisoning, process
isolation and statistics are **untouched**.

## Gates enforced in code, not in prose

* **Device identity.** `REMOTE_GPU_ID` must be set and equal the first token of
  `CUDA_VISIBLE_DEVICES`. This run: `CUDA_VISIBLE_DEVICES=5`,
  `MACA_VISIBLE_DEVICES=5`, `REMOTE_GPU_ID=5`. Physical GPU 5 only.
* **Idle.** `mx-smi` utilization <= 5%, memory <= 2048 MiB, and no foreign
  compute process, checked **before and after**. Foreign PIDs are distinguished
  from this process and its children via `ps --ppid`.
* **Isolation.** Each workload runs in a `spawn`-ed subprocess; no `sglang`
  module may be loaded in it.
* **Poison.** Both output buffers are NaN-filled before the first call, so a
  skipped launch cannot pass as a zero-diff comparison.

## Adapter contract

`make_case` reads shapes, dtypes, strides and `storage_offset` from the workload
row (`tensors["arg.0"]`, `tensors["arg.1"]`, `result`). Nothing is hardcoded. If
a row's recorded stride differs from a fresh contiguous allocation, the adapter
reproduces the captured layout with `as_strided` over a contiguous backing
buffer, so the candidate's unit-inner-stride guard is exercised on the real
layout. `args[2]` (bias) must be `None`; the adapter raises otherwise rather
than inventing an epilogue.

`call_baseline` -> `torch.mm(x, weight.t(), out=outputs[0])`.
`call_candidate` -> `supported(x, weight, out)` guard, then
`linear_mctlass(x, weight, out)`; uncovered shapes fall back to the baseline
explicitly. Neither allocates an output tensor.

`KDA_AA=1` routes the baseline into the candidate slot. The A/A geomean must be
~1.0; that is the check that the two timing slots are not biased.

## Tolerance

bf16: `atol=7e-2`, `rtol=2e-2`, from `llm/docs/llm_correctness_contract.md`.
**Not widened for this task.** The candidate's measured error is inside the
baseline's own envelope (see `docs/results.md`); the NO-GO is a performance
verdict, not a numerics verdict.

## Estimator

Per workload: 7 trials, fresh tensors each trial, seed
`1234 + trial*1000003 + sha256(id)[:2]`. 10 warmup runs of each side. Inner
iteration count calibrated per side to reach a 1000 us sample, capped at 4096,
then **forced to a single common value** `max(baseline_inner, candidate_inner)`
for both sides (Patch 3). A/B order randomized per trial. Both **CUDA-event**
and **wall** microseconds are recorded per sample; the summarizer reports them
separately.

**Wall is the primary metric** for standalone operator call cost on this task,
because the deployed call is an eager python-level operator invocation and host
overhead is part of what production pays. Event explains the kernel change.
The two are never merged.

## Verdict rule

`bench/summarize_results.py`, three gates:
1. no failed rows,
2. production **wall** geomean > 1.0,
3. no production row below the regression floor.

Floor = **0.96**, from this chip's measured A/A artifact spread, not copied from
another platform. The C500 A/A run (`KDA_AA=1`, baseline on both sides, 13
production rows) gave **wall geomean 1.0045, min 0.965, max 1.038**. Identical
code therefore reads as low as 0.965 on this chip, so a 0.97 floor borrowed from
B200 would reject pure measurement noise. 0.96 sits just below the observed A/A
minimum. This task's own A/A confirmation is in `docs/run_log.md`.

The judge itself is self-tested (`--self-test`: a clean win must promote; a
failed row, a regression, and a sub-floor row must each block).

## The initialize-vs-kernel decomposition

`bench/probe_overhead.py` exists because "MCTlass is slower" is not a bound.
It times six paths on identical tensors with the same event+wall estimator:

| path | what it does |
|---|---|
| `baseline` | `torch.mm(x, weight.t(), out=o)` |
| `full` | `linear_mctlass(x, weight, out)` — setup + run, as shipped |
| `probe_full` | `mod.probe_full(...)` — must be bitwise equal to `full` |
| `h2d` | metadata fill + one 80-byte pinned async H2D only |
| `setup` | `h2d` + `Arguments` + `get_workspace_size` + `initialize()` |
| `run` | `run()` **only**, on the operator `setup` last initialized |

`run` is the decisive measurement: it is the candidate with `initialize()`
hoisted out of the hot loop entirely. If run-only is still far below baseline,
the kernel is the bound and the setup-overhead explanation is ruled out by
data. The script also cross-checks that `probe_full` is bitwise equal to the
shipped `linear_mctlass` and that a run-only replay is numerically correct, so
the run-only timing cannot be measuring a kernel that skipped its work.

An HBM copy roofline (256 MiB device-to-device `copy_`) anchors the achieved
bandwidth of both sides.
