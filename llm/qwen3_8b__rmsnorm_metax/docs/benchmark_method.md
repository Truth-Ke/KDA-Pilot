# Benchmark method — qwen3_8b__rmsnorm_metax

## Harness

`bench/benchmark.py` is the shared
`llm/docs/standalone_llm_benchmark_template.py` (the verified copy inherited
from this task's reference harness) with the documented MetaX deltas below.
The task copy is byte-identical to
`llm/docs/standalone_metax_benchmark_template.py` (`cmp` clean). Timing,
calibration, A/B ordering, statistics, poisoning and isolation are otherwise
untouched.

### Delta 1 — MetaX gates (`bench/metax_gate.py`)

- **Device identity**: `REMOTE_GPU_ID` must be set and equal the first token of
  `CUDA_VISIBLE_DEVICES`, so a result can never be attributed to an ambiguous
  card.
- **Idle card before and after**: `mx-smi` utilization ≤ 5%, memory ≤ 2048 MiB,
  and no foreign compute process. Own PIDs are excluded from the process check.
- **Isolation**: every measurement worker asserts that no `sglang` module is
  loaded in the process.

### Delta 2 — poison self-test

Before any measurement, the parent proves its comparator can fail: a NaN-filled
output must be rejected by `_default_compare`. A gate that cannot fail is not a
gate.

### Delta 3 — device-information tool

`_smi_tool()` selects `mx-smi` on MetaX; the NVIDIA query flags are used only
on NVIDIA hardware.

### Delta 4 — one common inner count for both sides

The template calibrates each side independently, which lets the faster side run
a shorter timing window. The MetaX rules require one common count; the harness
takes `max(calibrated_baseline, calibrated_candidate)` and uses it for both
sides in every trial.

## Adapter symmetry (`bench/adapter.py`)

- `make_case` builds x, weight and **preallocated** output buffers per side from
  the frozen workload record (shapes, dtypes and eps come from the capture,
  never from a hardcoded guess). Fresh random inputs per trial.
- `call_baseline` is one adapter frame plus the deployed `flashinfer.norm.rmsnorm`
  call with a destination-passing `out`.
- `call_candidate` is one adapter frame plus the candidate, which owns its own
  dispatch and falls back to the deployed baseline for uncovered shapes. The
  candidate is **not** wrapped in an extra guard call on the timed path.
- `KDA_AA=1` routes both sides through the deployed baseline (A/A check).

Excluded symmetrically on both sides: SGLang's `torch.ops.sglang.rmsnorm`
dispatcher hop and the production `torch.empty_like` output allocation. Both
belong to the deployment but not to either library-level function, so the
measured baseline is a *lower bound* on deployed call cost.

## Timing policy

- One isolated spawn subprocess per workload; the same physical card for
  correctness, benchmark and A/A.
- 7 trials; fresh seed per trial; 10 warmup calls per side per trial.
- Inner-loop amplification: double until the event sample is ≥ 1000 µs or the
  inner count reaches 4096; the same (max) count is used for both sides.
- **Event latency**: same-stream `torch.cuda.Event` window divided by inner
  iterations. This explains the kernel change.
- **Wall latency**: `perf_counter` around the same window, including Python
  dispatch, the wrapper, the launch and the end-of-window sync, divided by
  inner iterations. **Wall is the primary metric** for standalone operator call
  cost on this task.
- A/B order is chosen per row from the workload id (deterministic), then
  alternates every trial, so reruns are comparable and neither side always
  owns the first timing slot.
- Median/mean/std/min/p10/p90 are kept per row; raw per-trial event and wall
  samples are in `bench/results.jsonl`.
- Output buffers are poisoned with NaN before the untimed correctness call in
  every trial; a skipped or partial launch is therefore visible.

## Correctness gate inside the benchmark

Every trial compares candidate vs baseline with the frozen bf16 tolerance
`atol = 7e-2`, `rtol = 2e-2` (from `llm/docs/llm_correctness_contract.md`),
frozen **before** any tuning and never widened. A mismatch marks the row
`INCORRECT` and invalidates the run.

`bench/correctness.py` runs the two error layers separately before the
benchmark: baseline vs an independent fp32 oracle, and candidate vs baseline
and vs the oracle. It also runs a contract edge grid: rows {1, 2, 38, 4096} ×
hidden {512, 2048, 4096, 6144} bf16, fp16, row-strided (last dim contiguous),
3D input, and a 16-byte-misaligned buffer.

## Tolerances and contract (frozen)

| dtype | atol | rtol |
| --- | --- | --- |
| bf16 | 7e-2 | 2e-2 |
| fp16 (edge grid only) | 3e-3 | 3e-3 |

## JIT and autotune

No autotune is used. The first call in a worker compiles or loads the mcTriton
kernel from the Triton disk cache; that cost is outside the timed region
(warmup absorbs it) and is reported separately in `docs/run_log.md`. The formal
benchmark is steady-state only.

## Verdict rule

`bench/summarize_results.py`: no failed rows; production-row wall geomean > 1.0;
no production row below the regression floor. The floor is set from this chip's
measured A/A spread (see `docs/run_log.md`), never copied from a B200 task.
Target is 1.2x; parity or regression is NO-GO with a named active bound.

## Commands (container, physical GPU 7 only)

```bash
bash tests/run_remote.sh correctness   # -> docs/correctness_report.json
bash tests/run_remote.sh probe         # deployed-chain + dispatch-fact probe
bash tests/run_remote.sh bench         # -> bench/results.jsonl
bash tests/run_remote.sh aa            # KDA_AA=1 -> bench/results_aa.jsonl
FLOOR=<from A/A> bash tests/run_remote.sh summarize   # -> docs/verdict.json
```

`tests/run_remote.sh` exports `PATH=/opt/conda/bin:$PATH` and
`CUDA_VISIBLE_DEVICES=7 MACA_VISIBLE_DEVICES=7 REMOTE_GPU_ID=7`, and `cd`s
inside the script so `nohup ... &` from any cwd is safe.
