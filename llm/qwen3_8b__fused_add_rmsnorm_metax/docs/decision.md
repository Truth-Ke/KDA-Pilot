# Decision ledger — qwen3_8b__fused_add_rmsnorm_metax

Required by `kda-pilot-detail.md` L30 (results go to run_log **and a decision
ledger**) and by the implementation plan §5.4 (`docs/decision.md`).

## Decision

**PROMOTE (standalone, qualified)** — recorded from the formal-repeat evidence
bundle `docs/acceptance_20261210T152829Z/` (review note:
`docs/acceptance_review_20261210T152829Z.md`).

The bundle's formal verdict is **PROMOTE** at the pre-registered A/A-derived
floor **0.98**, with all 9 aggregate gates passing across two independent A/B
repeats (run IDs `cb2705b28b2f42cdbc3387a0d5a3fde2` and
`a165067b5deb463eb46ed88a16a5bfbc`, both mode AB, 22/22 rows PASSED each).

- Prefill (M > 8): **verified**. Lower wall geomean 1.6008 over 10 production
  rows (720 calls); spread 1.788%; event geomeans 1.6561 / 1.6297.
- Decode (M ≤ 8): the recorded numbers clear the 1.2x advisory target at the
  unweighted regime level (lower wall geomean 1.2139 over 3 production rows,
  6552 calls; spread 4.691%), but the M=1 row reads 1.2122 / 1.1849 and the
  call-weighted decode geomean reads 1.2314 / 1.1970. The quiet-CPU condition
  below was not met and no quiet re-measurement is in scope, so decode is
  **UNVERIFIED** and the standalone decision carries that qualifier.
- Candidate route: **mcTriton** (routed by operator category).
- Promotion scope: **standalone accepted with the decode qualifier**. Production
  integration is a separate Integration PR and is `not_started`. The
  machine-readable `config.toml [promotion] standalone_status` remains
  `pending`; this review does not change promotion state.

### Superseded provisional decision (recorded earlier)

Retained for history; superseded by the formal-repeat decision above.

**PROVISIONAL**. Offline rescore of the saved run gives 1.2005x wall for
M ≤ 8 (1.1452x call-weighted) and 1.6154x for M > 8. This is an M-size split.
The saved repeat measured with a different inner-loop policy. A formal repeat
with balanced A/B order remains due. That formal repeat is the bundle cited
above.

## Evidence this decision rests on

| Artifact | What it establishes |
| --- | --- |
| `docs/acceptance_20261210T152829Z/` (manifest digest `4055597c…14814`) | Formal-repeat bundle: A/A calibration, two independent A/B repeats, AA/AB verdicts, acceptance report; manifest 16/16 verified and byte-identical to review base `83ef92e` |
| `docs/acceptance_review_20261210T152829Z.md` | Read-only review of the bundle: byte-identical verdict and report reproduction, independent regime recalculation, correctness audit, support table, and document-status reconciliation; the only network interaction was the plan-mandated review-only `ask-codex` cross-check |
| `bench/workloads.json` + `docs/captured_kernel_api_shapes.json` | Frozen production rows from a real C500 serving capture; warmup-only rows kept as regression, never dropped |
| `docs/correctness_report.json` | Saved numeric comparisons and alias/stride probes with fixed tolerances; byte-identical to the bundle correctness JSON |
| `bench/results*.jsonl` | Raw per-trial event and wall samples; idle gate before/after |
| `docs/results.md` | Historical per-row table and the named bound (superseded by the bundle for the current verdict) |
| `docs/baseline_source.md` | Deployed call chain and the loaded `.so` path |

## Measurement conditions that constrain this decision

- The formal floor is **0.98**, derived from the bundle's own A/A calibration
  (`min_aa_wall_speedup=0.991968`, `floor=trunc2(min_aa_wall_speedup-0.005)`)
  and frozen before the A/B judgment. The historical 0.96 floor belongs to the
  earlier run and is superseded by the bundle.
- Host load during all three runs was load1 ≈ 20–23 on 160 cores. The A/A
  calibration at that load shows no timing-slot bias, but the ledger's rule
  still applies: decode / small-M numbers are **UNVERIFIED** until re-measured
  quiet. The formal repeat records `host_load` in every run.
- XCORE clock: idle **428 MHz**, sustained load **1125 MHz** (2.63x), with ramp
  latency. Power mode reports **Normal**, not High; recorded, not changed,
  because that is a host-wide action on a shared machine.
- GPU 6 (physical; PCI `0000:3b:00.0`, UUID
  `GPU-e10795df-ae93-e389-eb71-d7d9026d7d13`) was idle at every start/end gate
  (utilization 0%, no foreign compute processes; own harness worker filtered).

## What would change this decision

- A quiet-CPU re-measurement of the decode rows; this would remove the
  UNVERIFIED qualifier on decode.
- For GEMM: a bf16 tensor-core small-M specialization appearing in a newer SDK,
  or evidence that the baseline is not already at the memory roofline.
- A different chip (C550) — none of these numbers transfer.

The GEMM bullet is retained pre-existing ledger history from before this RMSNorm
review; it is not applicable to this decision.

## Cost

Recorded in `docs/run_log.md`. Session-level token/USD cost is in the CLI
session logs under `/tmp/kda-metax/cli/logs_*/result.json`.
