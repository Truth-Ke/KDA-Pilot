---
name: metax-kernel-design
description: Choose a MetaX kernel algorithm, screen a candidate or diagnose a failed optimization on MACA. Use for implementation decisions once the operator contract and permitted routes are known.
---

# Choosing a kernel design

Use the task's metric and the deployed baseline. Paths below start at the
repository root. Keep decisions in the existing task run log.

## Route by dataflow

Evaluate MCTlassEx and MCTlass Base first. Complex production kernels
require the MCTlass family. Use mcTriton for simple work or to test a
hypothesis. Follow `llm/docs/metax_kernel_optimization_rules.md` §3.

If the exact Wiki query exits 3, choose terms from the dataflow (§7).
Trace each candidate from loads to stores. Ask which intermediate can
stay local and which operation forces it back to memory. Check whether
moving a transform across a reduction changes rounding or ordering.

## Find the work worth removing

Look up the same primitive or bottleneck in the task's results, run log and
related tasks. Reuse a prior conclusion only where its cause still applies.
For example, a missing specialization can change with the SDK. A redundant
pass disappears if the new baseline already fuses it.

Sketch the dataflow of one call. Mark what must be read, what survives the
call, what is materialized only between steps and what can be reused.
Choose a partition by asking which input will be reloaded when the grid
grows and who owns each output. Preserve mutation, ordering and precision.

Use observed calls × wall time to locate the largest recoverable cost when
counts represent the target mix. For latency targets, examine the requested
case directly. Compare the saving required to reach the target with the cost
the design can actually remove.

## Pick an experiment by symptom

| Evidence | Change one thing | Interpret the result |
| --- | --- | --- |
| Device work gets faster, total call stays flat | Measure the real wrapper against a prebound launch. Inspect launch gaps. | Reduce repeat setup if it explains the gap. Charge necessary packing and dispatch to the final path. |
| Repeated reads or intermediates dominate | Keep a reused tile local or stream partial results directly to their consumer. | Check whether saved traffic offsets extra live state, spills or recomputation. |
| Few independent tiles or long tails | Change the ownership of an output or split the reduction. | Count partial writes, synchronization and final reduction. Check non-divisible sizes. |
| Same shapes have different times | Hold sizes fixed and vary locality, valid fraction or load imbalance using a measured sample and a control. | Recover the relevant distribution before tuning. Include the cost of any reordering. |
| Tuning knobs produce identical timings | Compare the loaded specialization and generated code. | Drop equivalent candidates. Investigate a different dataflow if the limiting work is unchanged. |

When mcTriton is allowed (simple operator or proof), verify wave width, layout
conversions and actual pipeline lowering on the installed backend. For MCTlass,
verify the chosen specialization or supported composition, layout, epilogue and
any split synchronization with a small correctness probe.
Relevant page IDs include `lang-mctriton`, `technique-software-pipeline`,
`pattern-strided-layout-misread` and `api-mctlass-gemm-kernel-catalog`.
Use `external/metax-profile-skill/SKILL.md` for the measurement that
distinguishes the competing explanations.

## Screen cheaply, then validate the selected implementation

Check oracle sensitivity, output writes and the call boundary before tuning.
For a performance objective, rank the task's alternatives by likely saving
and correctness risk. Screen a costly row and a likely regression with
`--only` and a separate `--out`. Compare against the best correct version.

On a miss, use a control or profile to isolate the cost. Predict the effect
of changing the dataflow, then test it while the likely saving warrants it.
If a change loses, keep the best version and explain what the result ruled
out. Validate the selected dispatcher on all frozen rows with independent
repeats. Estimate alternatives only from paths actually measured.

## Worked example (illustrative)

A candidate eliminates a temporary. At the same input size the device time
falls from 20 to 14 µs, but wall time rises from 24 to 27 µs. The timeline
shows a new per-call layout conversion. A compatible-layout control costs
18 µs wall. The next experiment is to consume the original strides directly.
Test a non-contiguous case as well. The control estimates the opportunity.
Only the full call with the original inputs can justify keeping the change.
