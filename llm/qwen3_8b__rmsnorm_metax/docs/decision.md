# Decision ledger — qwen3_8b__rmsnorm_metax

## Decision

**PROMOTE (standalone).** The mcTriton candidate wins both measured regimes on
the frozen 22-row workload: decode **1.0834x** and prefill **1.2869x** as the
lower of three independent runs, each against the same round's measured A/A.

- Candidate route: mcTriton, cached `CompiledKernel.run` with the raw-stream
  fast path; the candidate owns its dispatch and falls back to the deployed
  flashinfer baseline for uncovered contracts.
- Promotion scope: task-local only. Production integration is `not_started`
  and must replace the deployed `sglang.srt.layers.layernorm.rmsnorm` call in an
  isolated checkout, then re-measure there.

## Evidence this decision rests on

| Artifact | What it establishes |
| --- | --- |
| `bench/workloads.json` + `docs/captured_kernel_api_shapes.json` | 22 rows (13 production) frozen from a real Qwen3-8B C500 serving capture; re-derived identically from raw records (`FREEZE OK`) |
| `bench/results_accept_{aa,run1,run2,run3}.jsonl` | 1 A/A + 3 independent A/B runs, same card and code hash |
| `docs/verdict_accept.json`, `docs/accept_summary.txt` | Machine verdict: all nine gates pass, including independent/comparable retests and formal_repeat; exit 0 |
| `docs/correctness_report.json`, `docs/correctness_accept.json` | 22 frozen rows + 29 edge rows (M=2/38, strided, 3D, fp16/fp64 fallback, 16-byte misaligned), `all_ok=true`; the acceptance report is the run against the merged source |
| `docs/dispatch.md` | Tile/warp/persistent alternatives measured and rejected; alignment class in the cache key |
| `docs/results.md` | Per-row tables, both regimes, and the formal-repeat table |

## Regime numbers (lower of 3 runs)

| regime | wall geomean | A/A reference | spread |
| --- | ---: | ---: | ---: |
| decode (M <= 8) | **1.0834x** | 1.0011 | 1.35% |
| prefill (M > 8) | **1.2869x** | 1.0010 | 0.66% |

Decode is dispatch-bound: the deployed C++ path pays ~9.4 us per call, the
cached Triton launcher ~7.7 us, and the candidate's Python contract guard
~1.7 us. Prefill is bandwidth-bound: the deployed kernel reads each row twice,
the candidate once, and the candidate lands within ~5% of a pure-copy kernel
moving the same bytes.

## Conditions that constrain this decision

- Floor 0.96 from observed A/A row minima (this task has read 0.9678 in an
  earlier common-inner A/A; a quiet run reads 0.9966). No row is below the
  floor; the minimum production row is 1.064.
- Host CPU load is recorded with every run (load1 ~26 during acceptance, a
  shared machine). Decode conclusions are quoted against the same round's A/A
  for this reason.
- Numbers are C500-only and do not transfer to another chip.

## What would change this decision

- A quiet-CPU repeat showing decode at or below its measured A/A.
- A production integration measurement that loses the win (extra wrappers,
  allocation, or stream handling could erase a 1.08x dispatch gain).
