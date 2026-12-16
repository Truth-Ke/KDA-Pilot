# Run directory layout

One run, one directory, never reused. Cross-contamination between runs is the
most common way a profile becomes untrustworthy.

```text
profile/<run_name>/
  harness.py          imports the task's baseline/ and solution/ callables
  reports/            raw artifacts: *.json traces, mx-smi dumps
  analysis/           parsed output: per-kernel tables, derived ratios
  REPORT.md           the written conclusion
  env.md              clock, power mode, host_load, device identity
```

Rules:

- `run_name` encodes what was measured and when: `20261211-rmsnorm-m1024`.
- Do not copy an old `REPORT.md` forward; write a new one.
- `reports/` may contain large traces. They are evidence, not deliverables —
  do not stage them for a PR (see the repo's PR-scope rule).
- If two runs must be compared, keep them as siblings and diff in `analysis/`.
