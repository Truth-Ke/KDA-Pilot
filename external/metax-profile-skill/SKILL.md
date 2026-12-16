---
name: metax-profile-skill
description: Profile MetaX C500/C550 kernels on MACA and use measured evidence to choose the next optimization or explain a performance limit.
---

# MetaX C500/C550 Kernel Profiling

**When to use:** the user asks to profile a MetaX kernel, explain its performance,
find its bottleneck, or write an optimisation plan grounded in measurement.
Triggers: "profile X", "why is this slow", "what's the bound", "prove it".

Read the task's target chip and probe the actual device, SDK and available
tools. The hardware figures and examples below come from a C500 with MACA
3.10.1.x. Recalibrate on the selected device before using them for decisions.

---

## Golden rule

**Profile → Diagnose → Plan, in that order. Never guess.**

MACA gives you less than NCU does, so the temptation to fill the gap with
plausible-sounding numbers is stronger. Do not. Every number you report must
come from a command whose output you actually saw. When a metric is
unavailable, write **"not measured"** and say why — that is a stronger report
than a fabricated occupancy figure.

---

## What this skill can and cannot give you

| NVIDIA capability (`ncu-report-skill`) | MACA equivalent | Status here |
| --- | --- | --- |
| Per-kernel device time and call count | `torch.profiler(activities=[CUDA])` → `key_averages().self_device_time_total` | **works** — see `reference/03-collection.md` |
| Host API + launch timeline (nsys) | `mcTracer -t api,stream` → Chrome-trace JSON | **works** |
| Clock / power / utilisation evidence | `mx-smi --show-clock`, `--show-power-mode`, `--show-dpm` | **works** |
| Environment and diagnostics bundle | `mx-report` | **works** |
| Hardware counters: occupancy, memory throughput, stall reasons, instruction-level | — | **NOT AVAILABLE** |
| Per-line source attribution / SASS↔source mapping | `mxobjdump` + `-lineinfo` exist in the toolchain, but the NCU-style report pipeline does not | **NOT AVAILABLE as a report** |
| Warp-specialisation `clock()` timeline | — | **NOT AVAILABLE** |
| A/A noise characterisation of the harness itself | measured by `bench/summarize_results.py` on real hardware | **works, and is mandatory** |

**Because the counter layer is missing, the evidence bar changes.** A no-go is
not "NCU showed 30% occupancy". It is:

```text
measured roofline  +  per-kernel attribution  +  a named active bound
```

Worked example from this repo (`llm/qwen3_8b__linear_gemm_metax`): a 256 MiB
device-to-device copy measured **1333.5 GB/s**; the deployed baseline moves the
weight bytes of a decode GEMM at **1267–1586 GB/s (95–119 % of that copy rate)**
while the MCTlass candidate reaches **227–603 GB/s (17–45 %)**. The gap motivates a memory
access experiment. Compare a read-only stream at the same working-set size
before concluding that the deployed kernel has exhausted bandwidth.

---

## Quickstart (when someone says "profile this kernel")

0. **One run directory per run** under `profile/<run_name>/`, never reuse one.
   It holds `reports/`, `analysis/` and `REPORT.md`. See
   [`reference/00-directory-layout.md`](reference/00-directory-layout.md).

1. **Decide what you are profiling.** Which dispatch path, which shapes, which
   question. Use representative shapes from the task's frozen `bench/workloads.json`
   — never a round synthetic size. A profile of `(4096, 4096)` tells you nothing
   about a decode workload that runs at `M=1`.

2. **Reuse the task's own callables** as the harness. There is no separate
   `.cu` template to fill in: import `baseline/…` and `solution/…` through a
   script under `profile/<run_name>/harness.py`. See
   [`reference/02-harness-guide.md`](reference/02-harness-guide.md).

3. **Collect.** Per-kernel attribution first (it is cheap and answers most
   questions), then `mcTracer` only if you need launch behaviour. See
   [`reference/03-collection.md`](reference/03-collection.md).

4. **Record the clock and power state** in the same run directory. On this chip
   XCORE reads **428 MHz idle and 1125 MHz under load** (2.63x) with a visible
   ramp; a profile taken before the ramp measures a different machine.

5. **Work through the analysis dimensions that exist here.** See
   [`reference/04-analysis-dimensions.md`](reference/04-analysis-dimensions.md).
   Time attribution, dispatch vs kernel split, roofline headroom, tile
   granularity. The occupancy/stall dimensions are explicitly listed as absent.

6. **Match to the diagnosis playbook.** See
   [`reference/05-diagnosis-playbook.md`](reference/05-diagnosis-playbook.md).
   Signal → cause → next action, with the measured magnitudes from this repo.

7. **Write the report** at `profile/<run_name>/REPORT.md`. See
   [`reference/06-report-template.md`](reference/06-report-template.md).

---

## Three failure modes this skill exists to prevent

1. **Reporting a GPU number you did not measure.** MACA gives fewer counters, so
   the gap invites invention. Mark unavailable metrics as unavailable.
2. **Confusing device time with wall time.** `self_device_time_total` excludes
   Python dispatch, wrapper and sync. On this chip `torch.cuda.current_stream()`
   alone cost ~4.2 µs, which is larger than the kernel at decode shapes. Always
   report both, and say which one your conclusion rests on.
3. **Profiling at the wrong clock or under CPU contention.** XCORE ramps
   428→1125 MHz, and a Python-dispatch-bound candidate is inflated asymmetrically
   by neighbouring CPU load while a C++ baseline is not. Record
   `host_load` and the clock with every profile.

---

## File index

| File | Purpose |
| --- | --- |
| [`reference/00-directory-layout.md`](reference/00-directory-layout.md) | Run directory convention, one run per directory |
| [`reference/01-workflow.md`](reference/01-workflow.md) | End-to-end checklist and the stop condition |
| [`reference/02-harness-guide.md`](reference/02-harness-guide.md) | Building a harness from the task's own baseline/candidate callables |
| [`reference/03-collection.md`](reference/03-collection.md) | Copy-pasteable `torch.profiler`, `mcTracer`, `mx-smi` recipes |
| [`reference/04-analysis-dimensions.md`](reference/04-analysis-dimensions.md) | The dimensions that exist on MACA, and the ones that do not |
| [`reference/05-diagnosis-playbook.md`](reference/05-diagnosis-playbook.md) | Signal → cause → action, with measured magnitudes |
| [`reference/06-report-template.md`](reference/06-report-template.md) | Report structure, including the "not measured" section |
| [`reference/07-maca-metric-names.md`](reference/07-maca-metric-names.md) | Kernel-name patterns, `mx-smi` fields, clock domains |
| [`reference/08-common-issues.md`](reference/08-common-issues.md) | The traps that actually cost time on this container |
| [`reference/09-c500-hardware.md`](reference/09-c500-hardware.md) | C500 AP/L2/HBM facts and the roofline cross-check |
| `scripts/profile_kernel.py` | Attribution helper: baseline vs candidate, per-kernel device time |
| `scripts/roofline.py` | Measure copy throughput and compare logical traffic rates |
| `scripts/clock_watch.py` | Sample XCORE during a run so ramp is visible in the record |

## Relationship to the rest of the repo

- Verdicts come from `bench/summarize_results.py`'s exit code. Profiling
  **explains**, it never adjudicates.
- Gates and provenance live in `bench/metax_gate.py`.
- Task-local isolation still applies: never import SGLang to profile.
- This skill is a hand-written distillation. Do not vendor the whole
  235-skill `metax_agent4kernel` bundle into this repo without checking its
  upstream licensing.
