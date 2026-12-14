# Benchmark method — GAP-IDX-01 candidate-only consume score

Status: **CPU-only scaffold (2026-12-14). GPU timing is BLOCKED.** No GPU
measurement has been taken by this task in the current phase; the container
service is stopped and the GPU queue subsystem was recovering from a fault.
Any timing row must carry `measurement_status = gpu_measured` plus the
provenance below; a row without it is invalid.

## Baseline and candidate

| item | value |
|---|---|
| baseline kind | **binary/API** (no checkable source): the deployed `deep_gemm.int8_mqa_logits` via `flat_index_logits_tiles` |
| baseline package | `deep_gemm 0.6.0+maca3.10.0.4.dsv41torch2.10` (container 49477) |
| baseline signature | `int8_mqa_logits(q, kv, weights, cu_seq_len_k_start, cu_seq_len_k_end, clean_logits=False, backend='maca_c', schedule_meta=None)` — no `max_seqlen_k` |
| baseline tiling | deployed score budget `512 << 20` bytes; `rows = 1024` per tile at `lc = 131,072` |
| candidate | task-local mcTriton int8 scorer (`solution/candidate_scores.py`), score-only, candidate/block order output |
| candidate route | mcTriton (Reduction) unless the coordinator classifies the fused op as a GEMM, in which case MCTlassEx then MCTlass Base per `llm/docs/metax_kernel_optimization_rules.md` |
| output policy | both sides receive a preallocated `[rows, 8n]` fp32 buffer and run on the current stream; if the deployed API must allocate, both sides allocate and the allocation cost is reported separately |
| wrapper symmetry | the same task-local adapter shape for both sides; a pre-bound launcher is used in the timed region; a Python-dispatch-heavy candidate that wins on event but loses on wall is reported as such |

## Timing policy (MACA)

- **Wall latency judges the standalone operator call cost; event latency
  explains the kernel change.** The two families are reported separately and
  never merged.
- One common inner-iteration count for both sides, chosen so the faster side
  still has a sufficient window; alternate A/B order per trial.
- Report median, mean, std, min, p10, p90 and keep raw per-row event/wall
  samples.
- JIT compile, autotune, and warmup are recorded separately from steady-state
  latency; formal rows exclude JIT.
- MACA exposes **no hardware counters**. The roofline uses `torch.profiler`
  per-kernel device time, `mcTracer` (`-t api,stream`) where useful, and a
  measured copy bandwidth. Unavailable metrics are reported as
  **"not measured"**, never invented.
- The selected card must be idle before and after a run; record the physical
  id, PCI bus id, UUID, and `mx-smi --show-process` state.

## Frozen workloads

Source of truth: `bench/workloads.json`, derived from the M grid in
`docs/gap0.md` section 7 (13 unique rows: headline production, aggregate,
fallback controls, boundary rows, edge rows, and the conditional 2 GiB-budget
row).

Frozen workload sha256: `9bef79663025e849ee04f85650ce252ee3211f1a1729c46dce2a5807c952d471`

Validation:

```bash
python3 -I bench/validate_workloads.py --self-test
```

The validator checks the id set, schema, gate arithmetic, fallback/headline
consistency, and the frozen hash, then applies deliberate mutations and
requires every one to be rejected. Changing any row invalidates the freeze:
delete old results and remeasure both sides.

## Tolerances (provisional until the GPU envelope is frozen)

| layer | rule |
|---|---|
| per-head dot | int8 x int8 -> int32, exact (K = 128 is overflow-free) |
| candidate vs model | target bitwise at candidate columns |
| candidate vs deployed baseline | bitwise where achievable; otherwise report max abs/ULP per row and require the **selected-score multiset** to be identical, positions differing only on exact ties |
| masking | every invalid candidate column exactly `-inf`, no NaN |
| fallback rows | candidate not dispatched; deployed path bit-identical (poisoned buffers) |
| current `atol`/`rtol` | `0.15` / `1e-3` in the workload file are provisional; they are re-frozen only after `E_baseline_oracle` is measured against the deployed operator |

The deployed int8 epilogue (int32 dot, integer ReLU, fp32 weighted head sum in
four contiguous quads, TF32 cross-quad reduction, K scale after the head sum)
is modeled by `bench/correctness.py`; the deployed operator remains the
authority.

## Bench assets and the current blocker

The MetaX bench assets named by the rules
(`standalone_metax_benchmark_template.py`, `metax_bench_common/`,
`platforms/metax.py`) are **not present in this worktree snapshot**. Gate 1
timing is therefore BLOCKED with that named missing item. The NVIDIA template
must not be substituted. `scripts/run_gpu7.sh` is a manual environment fallback
from the earlier single-GPU probe, not a replacement for the official platform
probe.

## Commands (CPU-only, current phase)

```bash
python3 -I bench/correctness.py
python3 -I bench/validate_workloads.py --self-test
```

Both are stdlib-only and run without a GPU, SGLang, or network access.
