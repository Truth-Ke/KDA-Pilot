# Evidence artifacts

Only current-run evidence is kept in the task folder. Superseded round-0
logs, independent-inner cross-check dumps and prior-run jsonl copies were
pruned in round 1; the git history retains them if ever needed.

| Artifact | Why it is kept |
|---|---|
| `docs/bench_run_clean.log` | console log of the authoritative clean-checkout benchmark run |
| `docs/bench_aa_run_clean.log` | console log of the common-inner A/A run |
| `docs/correctness_run_clean.log` | console log of the expanded correctness run |
| `docs/bench_floor_clean.log` | console log of the A/A floor derivation |
| `docs/bench_summarize_clean.log` | console log of the per-regime summarizer/verdict |
| `docs/bench_envelope_clean.log` | console log of the traffic-envelope diagnostic |
| `docs/envelope.json` | measured four-buffer traffic envelope (machine-limit anchor) |
| `docs/aa_summary.json` | A/A per-regime geomeans/minima, margin and derived floor (provenance is in `bench/results_aa.jsonl`) |
| `docs/verdict.json` | machine-readable per-regime verdict with the row-set gate |
| `docs/arbiter.log` | dispatch arbiter: the same kernel through `jit`, cached `CompiledKernel.run`, and the deployed path (M=1/8/1024/8192) |
| `docs/results.md` | per-regime tables, verdicts and interpretation |
| `docs/correctness_report.json` | full correctness evidence including expected-fail probes |
| `docs/captured_kernel_api_shapes.json` | captured shape metadata source |
| `docs/probe_deployed.log` | deployed-chain and dispatch-fact probe evidence |
| `docs/tune_warps.log`, `docs/tune_midm.log` | num_warps sweep evidence |
| `bench/results.jsonl` | raw per-trial benchmark samples and provenance |
| `bench/results_aa.jsonl` | raw per-trial A/A samples and provenance |
| `bench/results_accept_aa.jsonl`, `bench/results_accept_run1.jsonl` | independent replication on the merged tree, 2026-12-11, physical GPU 4. **Non-evidence run**: the remote bundle is not a git checkout, so it was run with `--allow-unverified-git`; the clean-checkout run above remains authoritative |
| `docs/verdict_accept.json`, `docs/accept_summary.txt` | replication verdict and console output |
