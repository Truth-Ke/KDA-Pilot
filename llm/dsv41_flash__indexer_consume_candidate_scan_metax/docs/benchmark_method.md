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
| output policy | the candidate writes into a preallocated `[rows, 8n]` fp32 buffer with no allocation in the timed path; the deployed API returns its own full-width output, so `call_baseline` copies it into the preallocated baseline buffer. That allocation+copy is part of the baseline call and is reported as an allocation/copy cost; it is not hidden. The fallback arm runs the deployed call into a preallocated scratch and gathers the candidate columns |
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

Frozen workload sha256: `38b1960ef829168749883e9e9492e92e43639d84aadca962ad03443a94ab4b31`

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
| candidate vs deployed baseline | **not bitwise-aligned yet**: the kernel epilogue uses `tl.sum` compiler trees, while the oracle models an adjacent-pair FMA and a sequential TF32 cross-quad sum. The comparison is therefore the documented fallback: every invalid cell exactly `-inf`, no NaN, valid-cell `max_abs`/`max_rel` within the frozen envelope, and the sorted finite candidate-view **score multiset** per row within the same envelope (`bench/compare_selected.py`). Bitwise is claimed only if the kernel is later rewritten to the modeled order and `E_baseline_oracle` proves it |
| masking | every invalid candidate column exactly `-inf`, no NaN; a finite value at an invalid column fails |
| fallback rows | candidate not dispatched; the deployed path runs and the candidate columns are gathered for a bit-identical comparison (poisoned buffers) |
| current `atol`/`rtol` | `0.15` / `1e-3` in the workload file are provisional; they are re-frozen only after `E_baseline_oracle` is measured against the deployed operator |

The deployed int8 epilogue (int32 dot, integer ReLU, fp32 weighted head sum in
four contiguous quads, TF32 cross-quad reduction, K scale after the head sum)
is modeled by `bench/correctness.py`; the deployed operator remains the
authority. The intra-quad pair order and the sequential cross-quad order are
**assumptions** pending the Gate 1 `E_baseline_oracle` measurement; they are
recorded in `docs/codex_semantics_review.md`.

## Workload contract and re-freeze protocol

`bench/workloads.json` freezes the shape/dtype/stride/scalar contract for all
13 rows (including `blocks`/`lens` dtypes and `weights`/`k_scale`/`lens`
strides). The per-id values (`rows`, `lc_min`, `lc_max`, `n_blocks`,
`candidate_width`, fallback/headline flags, `reduction`) are pinned in
`bench/validate_workloads.py` independent of the file hash.

`atol`/`rtol` are **provisional** until Gate 1 measures `E_baseline_oracle`.
When the envelope is frozen:

```bash
# 1. update atol/rtol in bench/workloads.json only
# 2. validate the schema and rewrite the single frozen hash line
python3 -I bench/validate_workloads.py --refreeze
# 3. delete old results and remeasure both sides
```

`--refreeze` refuses unless the schema and the per-id table validate, rewrites
only the `Frozen workload sha256:` line in this document, and prints the old
and new hashes. The current freeze after the round-2 contract extension is
`38b1960ef829168749883e9e9492e92e43639d84aadca962ad03443a94ab4b31` (previous:
`9bef79663025e849ee04f85650ce252ee3211f1a1729c46dce2a5807c952d471`).

The `consume_aggregate_8k` row is a **composite** row: the single-call harness
must run its per-chunk rows and aggregate outside the harness. The dry-run
records it as `aggregate: true`; a real run selecting it raises a clear
`NotImplementedError` rather than silently measuring one 131,072-row call.

## Bench assets (resolved)

The official MetaX assets are resolved from the main KDA-Pilot repository
commit `9d37021` and copied into this task:

| task file | source | sha256 |
|---|---|---|
| `bench/benchmark.py` | `/home/tk/work_new/data/KDA-Pilot/llm/docs/standalone_metax_benchmark_template.py` | `887c31e6276f68a1e3af45a97959aadeb84ed0e9172fad959a986cc2278976c4` |
| `bench/metax_gate.py` | `/home/tk/work_new/data/KDA-Pilot/llm/docs/metax_bench_common/metax_gate.py` | `26528ee4a1a279a5048e51560101f8f4ba8b04ac71b6885ad1e46f10c0a443fc` |
| `bench/metax_bench_common/README.md` | `/home/tk/work_new/data/KDA-Pilot/llm/docs/metax_bench_common/README.md` | `61c963bbcdbb41db5ab88f4249dfa9ad0da205c4535ebd9d10d1eea2cfe002c0` |
| `bench/metax_bench_common/metax_gate.py` | same as `bench/metax_gate.py` | `26528ee4a1a279a5048e51560101f8f4ba8b04ac71b6885ad1e46f10c0a443fc` |
| `bench/metax_bench_common/summarize_results.py` | `/home/tk/work_new/data/KDA-Pilot/llm/docs/metax_bench_common/summarize_results.py` | `6fdb10952b183d68c246cb90a06831076f8b3ffe72f890e83232dbad1a90a9cc` |

`platforms/metax.py` remains a main-worktree untracked file
(`/home/tk/work_new/data/KDA-Pilot/platforms/metax.py`, sha256
`293c71a6f5201206c90f00824364a427a492703aae51789affabc08de03511c9`) used only
for container environment setup; it is not copied because the runner does not
import it. The NVIDIA template is not substituted.

**Only GPU timing is blocked**, by the coordinator GPU recovery/physical slot
and the 128K `long1` trace/counter. `scripts/run_gpu7.sh` is a manual
environment fallback from the earlier single-GPU probe, not a replacement for
the official platform probe.

## Commands (CPU-only, current phase)

```bash
python3 -I bench/correctness.py
python3 -I bench/test_contract.py
python3 -I bench/test_candidate_index.py
python3 -I bench/l2_working_set.py --self-test
python3 -I bench/validate_workloads.py --self-test
python3 -I bench/compare_selected.py --self-test
python3 -I scripts/candidate_route_audit.py --self-test
python3 -I scripts/candidate_route_audit.py --path solution
python3 -I bench/benchmark.py --dry-run --out bench/results.jsonl
python3 -I scripts/check_results.py --self-test
python3 -I scripts/check_results.py bench/results.jsonl
```

The dry-run executes in a stdlib-only preflight **before** any torch import:
it validates and hashes the workload file, builds the candidate/fallback
dispatch table, and writes one JSONL record with
`measurement_status = cpu_only`, `gate_status = BLOCKED`, the named missing
item, versions (torch/triton marked not imported), and artifact hashes. It
contains no timing or speedup field. A non-dry-run invocation without
`KDA_GPU_SLOT_ASSIGNED=1` and `KDA_GPU_ID` writes a `blocked` record and exits
nonzero instead of producing timing rows.

All CPU commands are stdlib-only and run without a GPU, SGLang, or network
access.
