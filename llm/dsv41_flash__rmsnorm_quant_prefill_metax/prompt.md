# KDA-Pilot task: dsv41_flash__rmsnorm_quant_prefill_metax (resume handover)

Target GPU: **MetaX C550**, physical GPU0 only (`CUDA_VISIBLE_DEVICES=0`), `taskset -c 240-255`. Host `root@10.140.158.130:49152`
(the 49459 container is retired). Model
`/mx-data/models/DeepSeek-V4.1-Flash-W4A8-PerChannel`.

## Why this task
This continues the previous KDA task **rmsnorm-quant-prefill-c550** from its handover, not a
new search. Read first, in order:
1. `docs/handover.md` — state, conclusions, exact next commands, evidence/hashes.
2. `docs/process.md` — what was tried and why.
3. `task.yaml` / `STATUS.md`.
4. The original task dir `/home/tk/work_new/data/kda-tasks/rmsnorm-quant-prefill-c550`
   (full evidence, runs, scripts; read-only reference).
5. `../docs/metax_kernel_optimization_rules.md`, `external/MetaX-KernelWiki`,
   `external/metax-profile-skill`.

## Operator / next step
Re-run Gate 0/1 on the new 49152 container (GPU0 window), re-verify candidate_001 (1.29-1.83x operator, ~0.81% e2e), rebuild activation/coverage and request the e2e window. Do not enable MX_ENABLE_FUSE_RMSNORM_QUANT (only _PREFILL per the request).

## Guardrails
- Single machine, single instance; service is stopped and coordinator-owned.
  Never start/stop/restart the service; never touch the 49300 0.5.21 service.
- Use only physical GPU0 only (`CUDA_VISIBLE_DEVICES=0`), `taskset -c 240-255`; run the task's GPU-free check (`mx-smi`) before every
  run; no stacking.
- No `numactl --membind` (host OOM policy); monitor `memory.current`.
- Cold/warm: same cache regime across arms; one unmeasured warmup round per
  service start; confirm no `took ... to compile after serving started` in
  measured rounds; record loadavg/numastat/GPU clocks/cache hit.
- Policy 12: prove activation (env + maps/counter + expected shape) before any
  e2e arm; unactivated arm is invalid. A candidate must beat the A/A band by
  >=0.5% e2e to be kept.
- Never fabricate benchmark/correctness/profiler evidence; keep raw JSONs,
  logs, commands and hashes under `docs/`/`runs/`.
- Record your trajectory: commands, outputs, decisions, failures and timings in
  `docs/process.md`; the launcher preserves the agent transcript in the run's
  trajectory directory.

## Definition of done
The next operator-level result and/or e2e candidate from the handover with
correctness+benchmark evidence, activation/coverage, and (if it passes) the
env-gated integration patch into `/root/metax_sglang`; otherwise a recorded
negative with the exact reason and the next direction.
