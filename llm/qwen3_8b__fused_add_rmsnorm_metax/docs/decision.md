# Decision ledger — qwen3_8b__fused_add_rmsnorm_metax

Required by `kda-pilot-detail.md` L30 (results go to run_log **and a decision
ledger**) and by the implementation plan §5.4 (`docs/decision.md`).

## Decision

**PROVISIONAL**. Offline rescore of the saved run gives 1.2005x wall for
M ≤ 8 (1.1452x call-weighted) and 1.6154x for M > 8. This is an M-size split.
The saved repeat measured with a different inner-loop policy. A formal repeat
with balanced A/B order remains due.

- Candidate route: **mcTriton** (routed by operator category, plan §6.1).
- Promotion scope: **pending task-local promotion**. Production integration is a separate
  Integration PR (plan §8.2) and is `not_started`.

## Evidence this decision rests on

| Artifact | What it establishes |
| --- | --- |
| `bench/workloads.json` + `docs/captured_kernel_api_shapes.json` | Frozen production rows from a real C500 serving capture; warmup-only rows kept as regression, never dropped |
| `docs/correctness_report.json` | Saved numeric comparisons and alias/stride probes with fixed tolerances |
| `bench/results*.jsonl` | Raw per-trial event and wall samples; idle gate before/after |
| `docs/results.md` | Per-row table and the named bound |
| `docs/baseline_source.md` | Deployed call chain and the loaded `.so` path |

## Measurement conditions that constrain this decision

- The historical rescore uses **0.96**. The saved A/A example uses different
  inner-loop settings. Establish the formal floor from a comparable repeat.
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
