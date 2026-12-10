# Decision ledger — qwen3_8b__linear_gemm_metax

Required by `kda-pilot-detail.md` L30 (results go to run_log **and a decision
ledger**) and by the implementation plan §5.4 (`docs/decision.md`).

## Decision

**Historical NO-GO.** The measured build trails the deployed baseline in
both shape regimes (0.2849x and 0.3769x wall). Small-M grid underfill and
metadata overhead are leads for the measured build. These measurements do
not establish HBM saturation. The current build changed its metadata path
after this run and still needs validation.

- Candidate route: **MCTlass Base** (routed by operator category, plan §6.1).
- Promotion scope: **task-local only**. Production integration is a separate
  Integration PR (plan §8.2) and is `not_started`.

## Evidence this decision rests on

| Artifact | What it establishes |
| --- | --- |
| `bench/workloads.json` + `docs/captured_kernel_api_shapes.json` | Frozen production rows from a real C500 serving capture; warmup-only rows kept as regression, never dropped |
| `bench/correctness.json` | Saved correctness for the previously measured build |
| `bench/results*.jsonl` | Raw per-trial event and wall samples; idle gate before/after |
| `docs/results.md` | Per-row table and the named bound |
| `docs/baseline_source.md` | Deployed call chain and the loaded `.so` path |

## Measurement conditions that constrain this decision

- Regression floor **0.96**, derived from this chip's A/A spread
  (geomean 1.0045, min 0.965, max 1.038) — not inherited from B200.
- XCORE clock: idle **428 MHz**, sustained load **1125 MHz** (2.63x), with ramp
  latency. Power mode reports **Normal**, not High; recorded, not changed,
  because that is a host-wide action on a shared machine.
- CPU contention inflates a Python-dispatch candidate asymmetrically. Any
  decode / small-M number must carry `host_load` and be re-measured quiet,
  otherwise it is UNVERIFIED.

## What would change this decision

- A quiet-CPU re-measurement of the decode rows.
- For GEMM: a bf16 tensor-core small-M specialization appearing in a newer SDK,
  or evidence that the baseline is not already at the memory roofline.
- A different chip (C550) — none of these numbers transfer.

## Cost

Recorded in `docs/run_log.md`. Session-level token/USD cost is in the CLI
session logs under `/tmp/kda-metax/cli/logs_*/result.json`.
