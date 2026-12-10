# Benchmark method — qwen3_8b__fused_add_rmsnorm_metax

## Harness

`bench/benchmark.py` starts from the shared
`llm/docs/standalone_llm_benchmark_template.py` via the verified
`qwen3_8b__rmsnorm_metax` copy (re-synced after the reference was updated to
force ONE common inner-iteration count for both sides,
`baseline_inner = candidate_inner = max(...)`, plan §10.1 — that block is
inherited verbatim), and carries exactly two documented deltas:

### Delta 1 — MetaX gates (inherited verbatim from the rmsnorm task)

- `bench/metax_gate.py` (copied verbatim): device identity
  (`REMOTE_GPU_ID` must equal the first token of `CUDA_VISIBLE_DEVICES`),
  idle-card checks before/after (util ≤ 5%, mem ≤ 2048 MiB, no foreign compute
  process), and the no-`sglang`-import isolation gate in every worker.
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

## Adapter state pools (bench/adapter.py)

- `make_case` allocates per-side pools `[cap, M, N]` for x and residual.
  `cap = min(4096, max(32, 2 GiB // slot_bytes))`. Large-M rows are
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
  deployed baseline explicitly; the frozen grid is all contiguous bf16.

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

## Verdict rule

`bench/summarize_results.py` (copied verbatim from the updated reference):
no failed rows; production-row wall geomean > 1.0; no production row below the
regression floor. **Floor = 0.96** for this chip, derived from the sibling
rmsnorm task's measured A/A (wall geomean 1.0045, min 0.965, max 1.038) — not
B200's 0.97. This task's own A/A re-measures the spread (docs/run_log.md).
Target 1.2x; parity/regression = NO-GO with a named bound.

## Commands (container, physical GPU 6 only)

Remote task dir (unique per coordinator instruction, to avoid collisions with
other sessions): `/tmp/kda-metax/tasks/fusedadd_agent/qwen3_8b__fused_add_rmsnorm_metax`.

```bash
bash tests/run_remote.sh correctness   # -> docs/correctness_report.json
bash tests/run_remote.sh tune          # num_warps sweep (pre-benchmark)
bash tests/run_remote.sh aa
bash tests/run_remote.sh bench --out bench/results_run1.jsonl
bash tests/run_remote.sh bench --out bench/results_run2.jsonl
bash tests/run_remote.sh summarize --floor "$task_floor" \
  --results bench/results_run1.jsonl --also bench/results_run2.jsonl
```

Set `task_floor` from the comparable A/A result. The summary writes the
verdict to `docs/verdict.json`.

`tests/run_remote.sh` exports `PATH=/opt/conda/bin:$PATH`,
`CUDA_VISIBLE_DEVICES=6 MACA_VISIBLE_DEVICES=6 REMOTE_GPU_ID=6` and cds inside
the script (safe under `nohup ... &`).
