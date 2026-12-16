# Benchmark method — qwen3_8b__fused_add_rmsnorm_metax

## Harness

`bench/benchmark.py` starts from the shared
`llm/docs/standalone_llm_benchmark_template.py` via the verified
`qwen3_8b__rmsnorm_metax` copy (re-synced after the reference was updated to
force ONE common inner-iteration count for both sides,
`baseline_inner = candidate_inner = max(...)`, plan §10.1 — that block is
inherited verbatim), and carries four documented deltas:

### Delta 1 — MetaX gates (inherited verbatim from the rmsnorm task)

- `bench/metax_gate.py` (inherited and extended): device identity
  (`REMOTE_GPU_ID` must equal the first token of `CUDA_VISIBLE_DEVICES`),
  idle-card checks before/after (util ≤ 5%, mem ≤ 2048 MiB, no foreign compute
  process), a runtime-UUID check (visibility-renumbered device 0 must match the
  mx-smi UUID of the pinned physical card), and the no-`sglang`-import
  isolation gate in every worker (run AFTER the adapter import, so it can see
  contamination the import chain introduced).
- `_poison_self_test()` in the parent: NaN output must be rejected by the
  default comparator.
- `_smi_tool()` picks `mx-smi` on MetaX instead of `nvidia-smi`.

### Delta 2 — in-place fresh-state prepare hooks (this task)

`metax_kernel_optimization_rules.md` §8: "For in-place operators, each timed
call needs its own initial state, prepared outside the timed region on both
sides." The raw template repeats one call on the same buffers, which for
fused-add would accumulate into the residual and change the workload. The
template cannot express per-call fresh state, so this copy adds the minimal
hook:

- Optional adapter API `prepare_baseline(workload, inputs, n)` /
  `prepare_candidate(workload, inputs, n)`.
- `_cuda_event_time_us(fn, inner, prepare=None)` calls `prepare(inner)` +
  `torch.cuda.synchronize()` AFTER the initial sync and BEFORE
  `start.record()` / `wall_start`. The event/wall window itself is unchanged.
- `_calibrate_inner(..., prepare=None)` forwards the hook to every probe.
- `_run_one_workload` calls the hooks before the correctness call (n=1), the
  warmup loop (n=warmup_runs), and every timed window (n=inner).
- `_inplace_skip_self_test()` runs in each worker when hooks are present:
  raw unmutated input state must be REJECTED against correctly mutated
  buffers (the in-place counterpart of the NaN poison self-test).

When the hooks are absent, behavior is byte-identical to the inherited
template. Timing, calibration doubling, A/B order alternation, inner-loop
amplification, statistics and isolation are untouched.

### Delta 3 — per-regime scoring and verdict (this task)

`bench/summarize_results.py` scores the captured workload as TWO regimes and
never as one aggregate headline:

- decode: captured M <= 8 (production rows M in {1, 7, 8}; 6552 of 7272
  production calls, 90.1%);
- prefill: captured M > 8 (720 of 7272 production calls, 9.9%; the M=13 row
  captured under `decode_bs1` is classified prefill by its captured M).

Each regime reports its equal-weight wall geomean with a fixed-seed bootstrap
95% CI, its within-regime call-weighted wall geomean with its own interval
(observed_calls weights), and its own verdict. A regime GO rests on the
equal-weight geomean; a sub-target row or call-weighted interval is disclosed,
not hidden. The
1.2x target applies per regime; a regime at parity or worse is NO-GO with a
named active bound. `bench/benchmark.py`'s summary event also emits only
per-regime descriptive geomeans. The regression floor is re-derived from the
common-inner A/A run (`bench/derive_floor.py`), not copied from another chip
or harness.

### Delta 4 — the configured public entry is the timed candidate (this task)

Both sides are timed as one bound callable through the same adapter shape, and
the candidate side is the configured public entry
(`config.toml` → `solution/fused_add_rmsnorm_mctriton.py::fused_add_rmsnorm_candidate`).
`prepare_<side>` resolves only the provenance label (`mctriton` /
`baseline-fallback`); it does not swap in a leaner callable, so the public
entry's own dispatch guard is part of the measured per-call cost — exactly what
an integrator pays. The guard runs the full `supported()` check on the first
call of each contract class (shape/dtype/device/contiguity/weight/pointer
class) and then pays a cheap contract-class key build plus dict lookups; the
launch itself is a prebuilt closure per compiled specialization. Unsupported
inputs still enter through the same public entry, which calls the deployed
baseline for anything out of contract. `probe__public_entry_fallback` exercises
strided and fp16 inputs through that entry and verifies exact baseline
agreement. A direct-decomposition note (bare entry, cached launch, adapter
cursor, public entry) is recorded in `docs/run_log.md`.

## Adapter state pools (bench/adapter.py)

- `make_case` allocates per-side pools `[cap, M, N]` for x and residual.
  `cap = min(4096, max(1, 2 GiB // slot_bytes))`. Large-M rows are
  memory-bound and calibrate to small inner counts; small-M rows have tiny
  slots — capacity always exceeds the calibrated inner count (verified
  per-row in the run log). A `prepare(n > cap)` raises, never silently reuses.
- `prepare_<side>(n)` fills n slots with i.i.d. `normal_(0,1)` from the trial
  seed (same seed, same generation order on both sides ⇒ slot i holds
  IDENTICAL initial state on both sides) and pre-builds the slot views
  OUTSIDE the timed region.
- `call_<side>` consumes slot `cursor++` — a list index, no copying, no
  allocation inside the timed region. Consuming an unprepared slot raises.
- The outputs lists are views of slot 0: the buffers the untimed correctness
  call actually mutates; the comparator reads the real mutated state.
- Poison policy: for in-place ops the output buffers ARE the input buffers;
  NaN-poisoning them would destroy the fresh initial state. `_poison_outputs`
  still runs, then prepare overwrites slot 0 with the fresh state. Skipped
  launches are caught by the skip self-test + the mutation/bit-exactness
  checks in `bench/correctness.py` instead.
- `KDA_AA=1` routes both sides through the deployed baseline (A/A check).
- Unsupported shapes (non-contiguous, non-bf16, ...) fall back to the
  deployed baseline explicitly; the frozen captured grid is all contiguous
  bf16, and two synthetic fallback rows (strided bf16 with last-dim stride 1,
  fp16) are timed through that route under the same harness. Their layouts
  come from the workload record (a flat per-slot base with as_strided views
  for strided rows), so timed calls see the recorded strides/dtype.

## Timing policy (unchanged from the template)

- One isolated spawn-subprocess per workload; same card for everything.
- 7 trials, fresh seed per trial; 10 warmup calls per side per trial.
- Inner-loop amplification: double inner until the event sample ≥ 1000 us or
  inner hits 4096; then BOTH sides use the max of the two calibrated counts
  (common inner, inherited from the updated reference), held across trials.
- Event latency: same-stream `torch.cuda.Event` window / inner.
- Wall latency: `perf_counter` around the same window incl. dispatch and the
  end-of-window sync / inner. **Wall is the primary metric** (standalone
  operator call cost); event explains the kernel change.
- A/B order alternates per trial by seeded coin flip.
- Median/mean/std/min/p10/p90 kept per row; raw samples in `bench/results.jsonl`.
- Correctness gate inside every trial: both mutated buffers compared with
  atol=7e-2, rtol=2e-2 (bf16, frozen BEFORE tuning; never widened).
- JIT excluded from steady state: first mcTriton compile measured separately
  (2.35 s cold, probe log); each worker's first call compiles/loads from the
  Triton disk cache before warmup.

## Verdict rule (per regime)

`bench/summarize_results.py` (task-owned per-regime version):
no failed rows; for EACH regime, the equal-weight production-row wall geomean
must be >= 1.2x; no production row may fall below the regression floor. Each
regime emits `GO` or `NO-GO` and, when NO-GO, a reason naming the bound
(regime geomean below target, parity/regression, or a below-floor row).
`promote` requires both regimes GO. There is deliberately no cross-regime
headline geomean. The floor is derived per A/A run from this task's
common-inner A/A (baseline on both sides, same harness) as
`max(0.90, min(0.99, observed_min - margin))`; the prior 0.96 figure came from
the sibling rmsnorm task and the older independent-inner harness and is only a
starting reference.

Common-inner A/A measured 2026-12-11 from the final clean checkout (24/24
workloads PASSED, 0 errors; the floor uses the 13 production rows): decode
wall geomean 1.0056 (min 1.0028, max 1.0111, bootstrap 95% CI
[0.9979, 1.0136]) and prefill wall geomean 1.0071 (min 0.9996, max 1.0121,
CI [1.0009, 1.0095]).
`bench/derive_floor.py` derives **floor = 0.99** (observed minimum 0.9996,
bootstrap 95% CI [0.9734, 1.0002], minus a 0.005 margin = 0.9946, capped at
0.99); that A/A-derived value gates the final run (`docs/aa_summary.json`,
`bench/results_aa.jsonl`). The A/A ran on commit `576bd11` from the clean evidence worktree; the measured git state, source/workloads hashes and harness
sha256 are in `bench/results_aa.jsonl`, and `docs/aa_summary.json` records the
derivation inputs (per-regime A/A geomeans/minima and intervals, margin,
floor).

## Provenance

`bench/benchmark.py` records in the provenance event: git commit + dirty
status, candidate source sha256, workloads sha256, a content hash for each of
the seven harness modules (benchmark, adapter, correctness, summarize_results,
metax_gate, validate_workloads, derive_floor), capture input path/sha256
(when the capture file is present in the container), torch/triton/sgl_kernel/
flashinfer/mcoplib versions, MACA SDK, Triton cache path, persistent-autotune
settings, physical GPU id, runtime UUID check (visibility-renumbered device 0
must match the mx-smi UUID of the pinned physical card), and idle before/after
snapshots. Each result row records the route, the candidate specialization
metadata (num_warps, block, EVEN, launch path, n_regs, n_spills, Triton
version), the per-row first-call wall cost (`first_call_us`, baseline and
candidate; the candidate's includes the Triton compile or disk-cache load),
and the loaded baseline `.so` path + sha256. JIT/autotune/warmup are excluded
from steady-state timing; the first-call fields report them separately.

## Envelope diagnostic

`tests/bench_envelope.py` measures a trivial mcTriton kernel with the same
two-read/two-write bf16 traffic as the fused-add contract (no reduction). It
anchors the prefill claim: the candidate should approach this envelope while
the deployed AOT baseline is far below it. It is a diagnostic, not the formal
benchmark; results are recorded in `docs/run_log.md`.

## Commands (container, physical GPU 6 only)

Evidence runs execute from the clean git checkout `/tmp/kda-ev10` (the
worktree at the final measured commit `576bd11`). The shared task copy at
`/tmp/kda-metax/tasks/fusedadd_agent/qwen3_8b__fused_add_rmsnorm_metax` is
used only for iteration/pre-measurement; its provenance is not evidence.

```bash
bash tests/run_remote.sh correctness   # -> docs/correctness_report.json
bash tests/run_remote.sh tune          # num_warps sweep (pre-benchmark)
bash tests/run_remote.sh envelope      # 4-buffer traffic envelope -> docs/envelope.json
bash tests/run_remote.sh bench         # -> bench/results.jsonl
bash tests/run_remote.sh aa            # KDA_AA=1 -> bench/results_aa.jsonl
FLOOR=<aa-derived> bash tests/run_remote.sh summarize  # -> docs/verdict.json
```

`tests/run_remote.sh` exports `PATH=/opt/conda/bin:$PATH`,
`CUDA_VISIBLE_DEVICES=6 MACA_VISIBLE_DEVICES=6 REMOTE_GPU_ID=6` and cds inside
the script (safe under `nohup ... &`).

## Clean-checkout reproducibility

The authoritative correctness, A/A and benchmark stages run from a clean git
checkout, not from the shared non-git task copy. The container was given git
2.43.0; round 1 left a depth-1 clone at `/tmp/kda-final`. For the final run a
thin git bundle carrying the round-1 commits was fetched into that repo and a
fresh worktree was checked out at the final commit `576bd11`
(`/tmp/kda-ev10`), so the evidence tree is a clean checkout of the measured
commit (status empty at the start of every stage). Every stage ran from
`/tmp/kda-ev10/llm/qwen3_8b__fused_add_rmsnorm_metax`. The benchmark's
provenance gate measures `git status` over the source/harness/workload/config
paths (`solution/`, `baseline/`, `tests/`, `config.toml`, the bench Python
files, `workloads.json`, `workload_manifest.json`); generated evidence under
`docs/` and the results jsonl files are excluded so a stage's own outputs do
not make the next stage look dirty. A separate field
(`git_status_task_subtree`, measured with `git -C ROOT status --porcelain -- .`)
records the whole task-folder status, including generated evidence. The
benchmark fails at startup on an
unavailable or dirty source state unless `--allow-unverified-git` is passed;
that flag is not used for the evidence run. The common-inner A/A is re-run
from this checkout after the public-entry change, and its provenance carries
the same commit/harness-hash fields as the formal benchmark.
