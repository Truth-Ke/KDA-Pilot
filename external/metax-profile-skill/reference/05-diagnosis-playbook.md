# Diagnosis playbook: signal → cause → action

Every row's magnitude was measured on this container or this repo, not assumed.

| Signal | Likely cause | Next action |
| --- | --- | --- |
| Candidate loses on wall but wins on per-kernel device time | host dispatch overhead | measure the dispatch path; compare `current_stream` cost; consider a cached launcher |
| Candidate's cost is flat as M grows below the tile height | tile granularity: paying for rows that do not exist | check the selected tile and compare another work partition |
| Logical traffic approaches copy rate | potential bandwidth pressure | match read/write mix and working set, test eliminating a pass |
| Logical traffic falls far below copy rate | irregular loads, low parallelism or launch cost | compare a contiguous control and inspect the launch timeline |
| Kernel level 1.28x but wall level 1.16x | dispatch eats the gain | report both; do not claim the kernel ratio as the result |
| Same code reads 0.96–1.01 in A/A | measurement noise, not a regression | derive the floor from A/A; a 1.0 threshold is unsatisfiable |
| A decode row swings 13.9 µs → 8.2 µs between runs | CPU contention, asymmetrically hurting the Python-dispatch side | record `host_load`; re-measure quiet; mark the row UNVERIFIED otherwise |
| Early trials slower than later ones at stable clock | first-trial cold effect | report it; do not let one trial define the median |
| Short benchmark measures a slower machine | XCORE ramp 428 → 1125 MHz | extend warmup; verify with `clock_watch.py` |
| Roofline comes out ~half the expected value | the measurement itself ran before the ramp | extend warmup and compare rates and clocks across repeats |
| Correctness passes but back-to-back calls with different outputs disagree | async state reuse (shared staging buffer) | this is a real defect, not a benchmark artefact — see the playbook note below |

## Note: "benchmark passes" does not mean "operator is correct"

A symmetric benchmark reuses identical tensors every iteration, which hides
state-reuse defects. In this repo a shared pinned staging buffer produced
**9 wrong results out of 10 shapes** when two calls with different destinations
were issued back to back with no synchronise — and every benchmark row passed.
Always add one targeted probe: two consecutive calls, different destination
tensors, no sync, compare both against a reference.

## Anti-patterns

- Quoting an aggregate geomean when decode and prefill behave differently. Split
  the regimes; they are different machines.
- Treating a 1.2x *target* as a *gate*. The gate is "significantly better than
  the measured A/A noise"; 1.2x is an aspiration.
- Reporting device time as if it were latency seen by a caller.
