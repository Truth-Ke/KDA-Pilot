# metax-profile-skill

Use the [profiling skill](SKILL.md) on C500 or C550 to investigate a
specific cost identified by the [kernel design skill](../../llm/skills/metax-kernel-design/SKILL.md).
Choose a measurement that can distinguish the competing explanations.

- The attribution helper accepts a four-argument normalization callable.
  For other interfaces use the task's own adapter and the [harness guide](reference/02-harness-guide.md).
- The clock watcher reports samples on the selected card. The copy benchmark
  reports median and best rates. Compare like access patterns and working sets.
- Use the [standalone scorer](../../llm/docs/metax_bench_common/README.md)
  for wall-time decisions. Summed kernel times help explain the result.

Measured numbers quoted throughout were
collected on the `kezengxiang_sglang` container (C500, MACA 3.10.1.11,
torch 2.10.0+metax3.10.1.3) on 2026-12-11.

## Layout

```text
SKILL.md                     entry point: capability map, quickstart, golden rule
reference/00               run-directory convention
reference/01               end-to-end workflow and checklist
reference/02               building a harness from the task's own callables
reference/03               collection recipes (torch.profiler, mcTracer, mx-smi)
reference/04               analysis dimensions that exist, and those that do not
reference/05               diagnosis playbook: signal -> cause -> action
reference/06               report template, including the "not measured" section
reference/07               MACA metric and clock names
reference/08               the traps that actually cost time here
scripts/profile_kernel.py  attribution: baseline vs candidate, device time
scripts/roofline.py        measure a copy reference on an idle card
scripts/clock_watch.py     sample XCORE so ramp is visible in the record
```

## Historical C500 observations

| Script | Command | Result |
| --- | --- | --- |
| `profile_kernel.py` | Historical RMSNorm capture, M=1024 N=4096, 50 iters | FlashInfer kernel **23.56 µs/call**, mcTriton kernel **18.34 µs/call**. The current helper collects each side separately. |
| `roofline.py` | `--gpu 2 --gemm-n 4096 --gemm-k 12288 --kernel-us 72.1` | clock verified at **1125 MHz** (boost); copy roofline **1300.2 GB/s**; decode GEMM **1396.2 GB/s = 107.4% of copy** |
| `clock_watch.py` | `--gpu 2 -- python tiny.py` | wrapped run 21.25 s: **min 428 / max 1125 MHz, only 3/55 samples at boost, first boost at t+7.16 s** |

### The roofline script was wrong the first time, and that is the lesson

First run with a 3-copy warmup returned **747.4 GB/s** — roughly half the true
value — because the clock had not ramped. Written naively it would have made
every kernel look like it was at 180% of roofline. Use `--warmup-seconds` to vary warmup. Check the median and peak copy rates across repeats, and sample clocks during the run with `clock_watch.py`.

The `clock_watch.py` result is the same lesson from the other side: a 21-second
program spent 95% of its life at 428 MHz. Any benchmark shorter than the ramp
measures the idle machine.

## Not included, on purpose

The 235-skill `metax_agent4kernel` bundle is a separate artefact with unclear
upstream licensing. This skill distils only what the measurement path needs.
Do not vendor that bundle into the repo without resolving its licence.
