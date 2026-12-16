# End-to-end workflow

From "profile this kernel" to a report you can defend.

```text
[1] Define the question
      ↓
[2] Pick representative shapes from bench/workloads.json
      ↓
[3] Create profile/<run_name>/, write env.md
      ↓
[4] Per-kernel attribution  (scripts/profile_kernel.py)
      ↓
[5] Wall time from the SAME harness, same shapes
      ↓
[6] Optional: mcTracer for launch behaviour
      ↓
[7] Roofline headroom  (scripts/roofline.py)
      ↓
[8] Analysis dimensions that exist here (reference/04)
      ↓
[9] Match to playbook (reference/05)
      ↓
[10] Write REPORT.md (reference/06)
```

## Checklist you must be able to answer before writing the report

- [ ] Which physical card, and was it idle before and after?
- [ ] What were XCORE and power mode during the run?
- [ ] What was `host_load`?
- [ ] How many warmup iterations, and did the clock reach boost?
- [ ] Which shapes, and why are they representative?
- [ ] Device time **and** wall time, both reported, with the conclusion stating
      which one it rests on?
- [ ] Which metrics are **not measured**, and what did you use instead?
- [ ] What is the named active bound?

## Stop conditions

- The card is not idle → stop, the numbers are void.
- The clock never reached boost → extend warmup or say so in the report.
- If a matched measurement leaves little headroom, test reducing the work itself.
- A correctness defect appears while profiling → report it; performance work on
  a wrong kernel is wasted.
