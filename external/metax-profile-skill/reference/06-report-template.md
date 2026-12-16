# Report template

```markdown
# Profile: <run_name>

## Question
<one sentence: what were you trying to find out>

## Conditions
- Physical GPU <id>, PCI <bus>, UUID <uuid>; idle before/after: <yes/no>
- XCORE <idle> MHz -> <loaded> MHz; power mode <Normal|High>
- host_load <load1> / <nproc>; warmup <n>; iters <n>
- Command: <exact command line>

## Result
| what | value | how measured |
| --- | --- | --- |
| baseline kernel | <x> us/call | torch.profiler self_device_time_total |
| candidate kernel | <x> us/call | same |
| baseline wall | <x> us | event/wall harness |
| candidate wall | <x> us | same |
| kernel-level ratio | <x>x | derived |
| wall-level ratio | <x>x | derived |
| copy roofline | <x> GB/s | scripts/roofline.py |
| baseline bandwidth | <x> GB/s (<p>% of roofline) | derived |

## Not measured
<list every metric this platform cannot give: occupancy, stalls, memory
throughput counters, tensor-core utilisation, per-line attribution. Say so
explicitly.>

## Diagnosis
<signal -> cause, citing reference/05 rows>

## Active bound
<the named bound, with the number that establishes it>

## Next action
<ranked, each with the evidence it depends on>
```

Rules for the written conclusion:

1. Never state a ratio without saying which clock produced it.
2. If device time and wall time disagree in direction, say so and explain.
3. If the baseline is at the roofline, the recommendation is "keep the baseline".
4. A no-go must name the bound. "Not faster" is not a bound.
