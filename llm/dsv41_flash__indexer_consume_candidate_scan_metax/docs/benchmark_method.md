# Benchmark method — GAP-IDX-01 candidate-only consume score

Status: **CPU lane complete; formal C550 GPU lane BLOCKED; C500 NON-DEPLOY
harness smoke taken (2026-12-14).** The coordinator opened the shared C500 test
host `10.201.6.8` / container `kezengxiang_sglang` (8× MetaX C500 63 GiB, MACA
3.10.1.11, driver 2.15.9, torch 2.10.0+metax3.10.1.3, mx-smi 3.100.0,
triton 3.6.0+metax3.10.1.3, deep_gemm 0.5.0+maca3.10.1.1). Every record from
that host carries `evidence_class = "non_deploy"`, `gpu_arch = "C500"`, and
`gate_status` at most `PARTIAL`; it is a harness smoke, **never** C550 Gate 1
evidence or a promotion basis. The C550 deployment container 49477 remains
stopped.

Any timing row must carry `measurement_status = gpu_measured` plus the
provenance below; a row without it is invalid.

## Baseline and candidate

| item | value |
|---|---|
| baseline kind | **binary/API** (no checkable source): the deployed `deep_gemm.int8_mqa_logits` via `flat_index_logits_tiles` |
| baseline package | C550 target: `deep_gemm 0.6.0+maca3.10.0.4.dsv41torch2.10` (container 49477, stopped); C500 test host: `deep_gemm 0.5.0+maca3.10.1.1torch2.10` — **a different wheel; not interchangeable** |
| baseline signature | `int8_mqa_logits(q, kv, weights, cu_seq_len_k_start, cu_seq_len_k_end, clean_logits=False, backend='maca_c', schedule_meta=None)` — no `max_seqlen_k` |
| baseline tiling | deployed score budget `512 << 20` bytes; `rows = 1024` per tile at `lc = 131,072` |
| candidate | task-local mcTriton int8 scorer (`solution/candidate_scores.py`), score-only, candidate/block order output |
| candidate route | mcTriton (Reduction) unless the coordinator classifies the fused op as a GEMM, in which case MCTlassEx then MCTlass Base per `llm/docs/metax_kernel_optimization_rules.md` |
| output policy | the candidate writes into a preallocated `[rows, 8n]` fp32 buffer with no allocation in the timed path; the deployed API returns its own full-width output, so the baseline closure copies it into the preallocated baseline buffer. That allocation+copy is part of the baseline call and is reported as an allocation/copy cost; it is not hidden. The fallback arm runs the deployed call into a preallocated scratch and gathers the candidate columns |
| wrapper symmetry | both sides are **bound once per case** in `make_case`: `_bind_deployed` imports the wheel, inspects `max_seqlen_k` once, and fixes kwargs; `make_candidate_launcher` validates once and returns a zero-argument kernel closure. `call_baseline`/`call_candidate` only invoke those closures; `bench/test_timed_path.py` enforces statically that the timed bodies contain no import, `inspect`, validation, or grid construction. A Python-dispatch-heavy candidate that wins on event but loses on wall is reported as such |

## Deployed window and width contract

`bench/adapter.py` mirrors the deployed `flat_index_logits_tiles` call
(MX `python/sglang/kernels/ops/attention/dsv4/index_logits.py:152-160,218-243`):

- **Per-row varlen window**: `starts` is an int32 `[rows]` vector (all zero for
  the single-request `long1` case) and `ends = lens` per row. The deployed
  caller passes `starts[tile]` and `starts[tile] + lengths[tile]`, never a
  scalar.
- **Score width**: `ceil_align(max(lens), 64)`
  (`FLAT_LOGITS_WIDTH_ALIGN = 64`); `k_payload`, `k_scale`, and the baseline
  output are built at that width. The 64-column alignment covers the
  block-wise reads past a row's end.
- **`max_seqlen_k`**: passed as `width` only when the installed DeepGEMM
  exposes the parameter (mirrors `_max_seqlen_k_kwargs`); the live 0.6.0 wheel
  has no `max_seqlen_k`, so the adapter omits it there.
- **Output shape**: the returned tensor must be 2-D with
  `shape[0] == rows` and `shape[1] >= width`; the baseline closure slices
  `output[:, :width]`. A narrower result raises with both shapes instead of a
  silent `copy_` error. The C500 wheel returns exactly `(rows, width)`; the
  `>=` rule covers a wheel that pads the compact width.

The stdlib dry-run records an `adapter_window_contract` block for all 13
workloads (`window_vectors`, aligned width, per-row lengths), so the window
logic is exercised without torch.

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

## Measured record schema and identity probes

`bench/result_schema.py` is the only writer of measured JSONL. It is
stdlib-only so the dry-run, the linter, and the tests share one schema:

| event | payload |
|---|---|
| `provenance` | common fields + `run_id`, `task_code_sha256`, `physical_gpu_id`, `pci_bus_id`, `gpu_uuid`, `idle_before`, `device_smi_before`, `settings`, `versions`, `gpu_arch`, `evidence_class`; **no timing** |
| `result` | common fields + the pident/identity block + `id`, `status`, `production`, `headline`, `fallback`, both `Stats`, raw event/wall samples, `speedup`, `correctness_rows`, `rows`; a `PASSED` row must carry both sides and a positive speedup, and a fallback row may not be headline |
| `summary` | common fields + identity + `idle_before`/`idle_after` + `headline` + `passed`/`total`; `gate_status = PASS` only for deployment-class evidence |
| `aggregate` | common fields + identity + `idle_after` + per-chunk rows + event and wall aggregate speedups + `target` + `meets_target` (wall vs target) + `work_model` + `plan` |

Common fields are `measurement_status`, `gate_status`, task, host, command, and
`versions`. Measured `versions` carries python, torch, torch_cuda, triton,
deep_gemm, MACA, kernel driver, mx-smi, and `task_code_sha256`; the C500 host
reports MACA 3.10.1.11 / driver 2.15.9 / mx-smi 3.100.0.

Identity is read from the machine, never synthesized:

- `mx-smi -L` is parsed **block-wise** (`GPU#0 MXC500 0000:08:00.0 Available
  (UUID: GPU-…)` starts a block; indented lines/table rows belong to it).
  `bench/result_schema.pci_bus_id_from_listing` and `uuid_from_listing` return
  exactly one match for the assigned physical id; a missing or ambiguous value
  is a `ValueError`.
- The torch device property on this MACA build returns the UUID **without**
  the `GPU-` prefix; the writer accepts it only when it matches
  `^GPU-[0-9a-fA-F-]+$` and otherwise falls back to the `mx-smi -L` UUID.
- A failed PCI or UUID probe writes a `blocked` record and exits 2 **before**
  any timing or tensor allocation.
- `evidence_class` is `deploy` only on a C550 host (or an explicit
  `KDA_EVIDENCE_CLASS`); C500 maps to `non_deploy` and unknown hosts to
  `unknown`. The linter rejects C500-as-`deploy`, and any
  `non_deploy`/`unknown` record with `gate_status = PASS`.

Every queue/JSON payload is filtered through `result_schema.public_workload`,
which drops every `_`-prefixed key (including the adapter's
`_generated_case` tensors) and keeps only JSON-safe workload fields. The
isolated runner reads the result queue **before** joining the worker and
terminates it on `queue.Empty`, so a large or unserializable payload cannot
deadlock the parent.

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
| correctness sample | `--correctness-rows N` compares only the first N rows per trial (timing still covers all rows). The default is 0 = all rows; the aggregate driver uses 256 because a full 8,368-row CPU comparison is ~137M cells per trial. The aggregate record declares its sample size |

The deployed int8 epilogue (int32 dot, integer ReLU, fp32 weighted head sum in
four contiguous quads, TF32 cross-quad reduction, K scale after the head sum)
is modeled by `bench/correctness.py`; the deployed operator remains the
authority. The intra-quad pair order and the sequential cross-quad order are
**assumptions** pending the Gate 1 `E_baseline_oracle` measurement; they are
recorded in `docs/codex_semantics_review.md`.

### C500 epilogue probe (NON-DEPLOY, 2026-12-14)

`scripts/epilogue_probe.py` separates three questions on 8 exact cells of
`edge_partial_newest_block` (GPU 7, seed 1) and the full-row comparison:

| question | result |
|---|---|
| candidate TF32 matches its own emulation | max abs **0.0036** — the kernel implements the planned epilogue |
| candidate plain fp32 matches exact per-cell math | max abs **0.0084** |
| installed `deep_gemm.int8_mqa_logits` matches exact per-cell math | max abs **76.07** on the 8 cells (full-row `candidate_plain` vs baseline max abs 664.0) |

The C500 wheel's epilogue is a different low-precision reduction from the
planned four-quad TF32 model; both deviate from exact fp32, neither matches the
other. Therefore the C500 wheel **cannot serve as the correctness oracle** for
the C550 semantics, and the provisional `0.15 / 1e-3` envelope is below that
wheel's own epilogue spread on synthetic uniform-int8 data. The eligible-row
harness smoke accordingly returns `INCORRECT` and writes no timing; it is
recorded as a NON-DEPLOY finding, not a candidate-kernel failure claim. The
tolerance is frozen only after `E_baseline_oracle` runs against the deployment
wheel.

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

The `chunk_aggregate_8k` row is a **composite** row: the single-call harness
must run its per-chunk rows through `aggregate_consume.py --run` and aggregate
outside the harness. The dry-run records it as `aggregate: true`; a real
single-call run selecting it raises a clear `NotImplementedError` rather than
silently measuring one 131,072-row call.

## Aggregate driver (8,368-token chunks)

```bash
python3 -I bench/aggregate_consume.py --self-test
python3 -I bench/aggregate_consume.py --operator-speedup 2.0
python3 -I bench/aggregate_consume.py --plan /tmp/plan.json
KDA_GPU_SLOT_ASSIGNED=1 KDA_GPU_ID=7 REMOTE_GPU_ID=7 \
  CUDA_VISIBLE_DEVICES=7 MACA_VISIBLE_DEVICES=7 \
  python3 -I bench/aggregate_consume.py --plan /tmp/plan.json --run \
  --out /tmp/aggregate.jsonl --correctness-rows 256
```

The driver splits the 131,072-row ramp into 8,368-row chunks (the last chunk
is partial), applies the request-level gate per chunk (13 of 16 chunks are
eligible; the first three keep the full-width score), and reports the
full-width work `Σ rows×lc_row`, the candidate work, the aggregate work
reduction (4.1876 in the model), the work-weighted aggregate speedup at a
given per-call `S`, and the minimum `S` for the 1.5x aggregate gate (1.5291).

`--plan PATH` writes the 16 production-geometry workloads
(`chunk_workloads`: 15×8,368 + 5,552 rows, `lc_min = start+1`,
`lc_max = end`, `n_blocks·8 = candidate_width`, `n_blocks` capped at 2,048).
`--run` executes each chunk through a fresh
`bench/benchmark.py --only <chunk> --correctness-rows N` subprocess, so the
device gate, idle checks, correctness gate, timing policy, and record schema
are exactly the single-call harness. It requires every chunk to pass, refuses
to aggregate chunks from different run ids/devices, then writes one
`event="aggregate"` record with the summed-median event speedup and the
summed-median wall speedup. **Wall is the judging metric** (plan AC-9), so
`meets_target`/`gate_status` use wall; event is explanatory. A run whose chunks
fail correctness exits nonzero and writes no aggregate timing row — no
skipping and no synthetic fill.

## Fallback dispatch counter

`bench/adapter.py` counts `call_candidate` dispatches and resets the counts per
case. `compare_outputs` fails an eligible row with zero eligible calls or any
fallback call, and a fallback row with zero fallback calls or any eligible
call, so a silently skipped or mis-dispatched launch is rejected. The fallback
arm runs the deployed path and gathers its candidate columns into the candidate
buffer; it proves the fill/mask behavior and the dispatch guard, not an
independent candidate execution. The bit-identity of that arm is therefore by
construction and is reported as such. The fallback arm is excluded from the
headline geomean (`fallback: true` rows cannot be headline), and its measured
time includes the deployed call plus the gather, so it is not a candidate
performance claim.

## Bench assets (resolved)

The official MetaX assets are resolved from the main KDA-Pilot repository
commit `9d37021` and copied into this task. The **source** hash is the
upstream file at `9d37021`; the **local copy** hash is the committed task
file (the benchmark copy also contains the stdlib preflight):

| task file | source | source sha256 | local copy sha256 |
|---|---|---|---|
| `bench/benchmark.py` | `/home/tk/work_new/data/KDA-Pilot/llm/docs/standalone_metax_benchmark_template.py` | `887c31e6276f68a1e3af45a97959aadeb84ed0e9172fad959a986cc2278976c4` | `1a0f3434a20676f59b80025c293dc6d132fa04420f846a9ee98d894626831c58` |
| `bench/metax_gate.py` | `/home/tk/work_new/data/KDA-Pilot/llm/docs/metax_bench_common/metax_gate.py` | `26528ee4a1a279a5048e51560101f8f4ba8b04ac71b6885ad1e46f10c0a443fc` | `26528ee4a1a279a5048e51560101f8f4ba8b04ac71b6885ad1e46f10c0a443fc` |
| `bench/metax_bench_common/README.md` | `/home/tk/work_new/data/KDA-Pilot/llm/docs/metax_bench_common/README.md` | `61c963bbcdbb41db5ab88f4249dfa9ad0da205c4535ebd9d10d1eea2cfe002c0` | `61c963bbcdbb41db5ab88f4249dfa9ad0da205c4535ebd9d10d1eea2cfe002c0` |
| `bench/metax_bench_common/metax_gate.py` | same as `bench/metax_gate.py` | `26528ee4a1a279a5048e51560101f8f4ba8b04ac71b6885ad1e46f10c0a443fc` | `26528ee4a1a279a5048e51560101f8f4ba8b04ac71b6885ad1e46f10c0a443fc` |
| `bench/metax_bench_common/summarize_results.py` | `/home/tk/work_new/data/KDA-Pilot/llm/docs/metax_bench_common/summarize_results.py` | `6fdb10952b183d68c246cb90a06831076f8b3ffe72f890e83232dbad1a90a9cc` | `6fdb10952b183d68c246cb90a06831076f8b3ffe72f890e83232dbad1a90a9cc` |

Gate 1 promotion additionally requires **production block tables** from the
coordinator capture; the adapter's synthetic tables (random with replacement
plus the newest block) are a scaffold-only deviation and cannot be promoted.

`platforms/metax.py` remains a main-worktree untracked file
(`/home/tk/work_new/data/KDA-Pilot/platforms/metax.py`, sha256
`293c71a6f5201206c90f00824364a427a492703aae51789affabc08de03511c9`) used only
for container environment setup; it is not copied because the runner does not
import it. The NVIDIA template is not substituted.

**Formal C550 GPU timing remains blocked** by the stopped deployment container
and the missing physical C550 slot, 128K `long1` trace/counter, operator
category decision, and production block tables. The C500 test host is a
separate, NON-DEPLOY harness environment; its records cannot satisfy those
missing items. `scripts/run_gpu7.sh` is a manual environment fallback from the
earlier single-GPU probe, not a replacement for the official platform probe.

## Commands (CPU-only, current phase)

```bash
python3 -I bench/correctness.py
python3 -I bench/test_contract.py
python3 -I bench/test_candidate_index.py
python3 -I bench/l2_working_set.py --self-test
python3 -I bench/validate_workloads.py --self-test
python3 -I bench/compare_selected.py --self-test
python3 -I bench/aggregate_consume.py --self-test
python3 -I bench/test_result_schema.py
python3 -I bench/test_timed_path.py
python3 -I scripts/candidate_route_audit.py --self-test
python3 -I scripts/candidate_route_audit.py --path solution
python3 -I bench/benchmark.py --dry-run --out bench/results.jsonl
python3 -I scripts/check_results.py --self-test
python3 -I scripts/check_results.py bench/results.jsonl
```

Measured invocation (identity contract above; `KDA_EVIDENCE_CLASS` defaults
from the GPU name):

```bash
python3 -I bench/benchmark.py --workloads bench/workloads.json \
  --only chunk_late_ramp_m1024 --out runs/<run>.jsonl
python3 -I bench/benchmark.py --dry-run --out /tmp/dry.jsonl   # no torch import
python3 -I scripts/check_results.py runs/<run>.jsonl           # event schemas
```

On the C500 test host every record carries `evidence_class = "non_deploy"` and
`gpu_arch = "C500"`; the linter rejects a C500 record labelled `deploy` or a
non-deploy record with `gate_status = PASS`. No C500 row is Gate 1 evidence.

The dry-run executes in a stdlib-only preflight **before** any torch import:
it validates and hashes the workload file, builds the candidate/fallback
dispatch table, and writes one JSONL record with
`measurement_status = cpu_only`, `gate_status = BLOCKED`, the named missing
item, versions (torch/triton marked not imported), and artifact hashes. It
contains no timing or speedup field. A non-dry-run invocation without
`KDA_GPU_SLOT_ASSIGNED=1` and `KDA_GPU_ID` writes a `blocked` record and exits
nonzero instead of producing timing rows.

The Gate 1 environment must export the same identity contract that
`bench/metax_gate.assert_device_identity()` enforces, and the stdlib preflight
checks it **before** importing torch:

```bash
export KDA_GPU_SLOT_ASSIGNED=1
export KDA_GPU_ID=<physical id>
export REMOTE_GPU_ID=<same id>
export CUDA_VISIBLE_DEVICES=<same id>
export MACA_VISIBLE_DEVICES=<same id, or unset>
```

Any mismatch (missing `REMOTE_GPU_ID`, a different id, an ambiguous visible
device, or an unexpected `MACA_VISIBLE_DEVICES`) writes a `blocked` record
naming the exact error and exits 2 before allocation.

All CPU commands are stdlib-only and run without a GPU, SGLang, or network
access.
