# Decision ledger — qwen3_8b__fused_add_rmsnorm_metax

## Decision

**PROMOTE (standalone).** Both regimes clear the 1.2x target on the accepted
clean-checkout run: small M (M <= 8) **1.2151x** — 3 production rows, 6552 of
7272 production calls (90.1%) — and large M (M > 8) **1.5976x** — 10 rows, 720
calls. There is deliberately no cross-regime headline; the two regimes have
different active bounds.

- Candidate route: mcTriton one-program-per-row, fp32 accumulation, cached
  `CompiledKernel.run` dispatch with a raw-stream lookup and a guarded public
  entry; `num_warps = 2` for 384 <= M < 1024, else 4.
- Promotion scope: task-local. Production integration is `not_started`; the
  integration PR must preserve the in-place contract on **both** buffers
  (residual <- bf16(x+residual); x <- bf16(rmsnorm(x+residual)*w)).

## Evidence this decision rests on

| Artifact | What it establishes |
| --- | --- |
| `bench/workloads.json` + `docs/captured_kernel_api_shapes.json` + `bench/workload_manifest.json` | 24 rows (13 production: 22 captured + 2 synthetic fallback probes, the latter `production=false`) from a real Qwen3-8B C500 capture; `validate_workloads.py` verifies the manifest |
| `bench/results.jsonl`, `bench/results_aa.jsonl` | Raw per-trial event and wall samples and the A/A control for the accepted run |
| `docs/verdict.json`, `docs/aa_summary.json` | Per-regime verdict (both GO) and the A/A-derived floor 0.99 (observed minimum 0.9996, margin 0.005) |
| `docs/correctness_report.json` | 48 rows: 44 pass + 4 expected-fail negative probes (`all_ok=True`, `expected_fail_ok=True`), including M=2/38, eps=1e-5, masked N=6144, exact x/residual aliasing, strided fallback, side-stream and monkey-patch rejection |
| `docs/envelope.json` + `tests/bench_envelope.py` | Measured four-buffer traffic envelope at M=8192 (185.89 µs, 1.444 TB/s); the candidate's 191.87 µs is within a few percent |
| `docs/results.md`, `docs/run_log.md`, `docs/dispatch.md`, `docs/artifacts.md` | Per-regime tables, the seven review rounds, dispatch rules, and the artifact inventory |
| `tests/dispatch_arbiter.py` | The kernel-vs-dispatch split: the same kernel launched through `jit`, cached `CompiledKernel.run`, and the deployed path |
| `bench/results_accept_{aa,run1}.jsonl`, `docs/verdict_accept.json` | Independent replication on the merged tree (non-evidence run: the remote bundle is not a git checkout, so it was run with `--allow-unverified-git`) |

## Regime numbers (accepted clean run)

| regime | wall geomean | call-weighted | bootstrap 95% CI | A/A |
| --- | ---: | ---: | ---: | ---: |
| small M (M <= 8) | **1.2151x** | 1.2156x | [1.2056, 1.2260] | 1.0056 |
| large M (M > 8) | **1.5976x** | 1.5976x | [1.5909, 1.6041] | 1.0071 |

Independent replication on the merged tree (2026-12-11, GPU 4, non-evidence
run): small M **1.2100x** (A/A 1.0058), large M **1.5989x** (A/A 1.0061), both
regimes GO — within 0.4% / 0.1% of the clean run. See `docs/results.md`.

Small-M measurements show launch path cost: the deployed Python wrapper + custom op + AOT path
costs ~10.8 µs bare, the candidate's cached run + raw-stream dispatch ~7.1 µs,
with the adapter/state-pool overhead narrowing the margin. At M=8192,
the candidate takes 191.87 µs of Event time, close to the measured
four-buffer traffic envelope of 185.89 µs.

## Conditions that constrain this decision

- Floor 0.99 from the task's own A/A (minimum 0.9996). Every production row is
  above 1.20.
- In-place operator: each timed call gets fresh state prepared **outside** the
  timed window on both sides; the poison check is the in-place mutation check
  (`_inplace_skip_self_test`), because a skipped launch would otherwise be
  invisible.
- The fallback bucket (strided bf16 0.998x, fp16 0.997x) is parity by design —
  the deployed path runs on both sides.
- Numbers are C500-only.

## What would change this decision

- A replication showing the small-M group below the 1.2x target or any row below the
  floor. (The acceptance replication on the merged tree is recorded in
  `docs/results.md`; a contended run is interpreted against its own A/A.)
- A production integration measurement that loses the dispatch gain, e.g. an
  extra wrapper, allocation, or stream handling on the hot path.
