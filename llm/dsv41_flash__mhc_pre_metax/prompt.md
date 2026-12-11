# KDA-Pilot task: dsv41_flash__mhc_pre_metax (resume handover)

Target GPU: **MetaX C550**, physical GPU1 only (`CUDA_VISIBLE_DEVICES=1`). Host `root@10.140.158.130:49152`
(the 49459 container is retired). Model
`/mx-data/models/DeepSeek-V4.1-Flash-W4A8-PerChannel`.

## Why this task
This continues the previous KDA task **mhc-pre-plain-c550** from its handover, not a
new search. Read first, in order:
1. `docs/handover.md` — state, conclusions, exact next commands, evidence/hashes.
2. `docs/process.md` — what was tried and why.
3. `task.yaml` / `STATUS.md`.
4. The original task dir `/home/tk/work_new/data/kda-tasks/mhc-pre-plain-c550`
   (full evidence, runs, scripts; read-only reference).
5. `../docs/metax_kernel_optimization_rules.md`, `external/MetaX-KernelWiki`,
   `external/metax-profile-skill`.

## Operator / next step
E (bitwise ext) is applicability-negative: serving quant_mode=none, fused_quant off. Do not re-run E. Continue the next applicable direction from the handover: F fused post+next-pre (needs the call-site patch, M<=60) or another mHC direction; first prove the call site is reachable in the deployed config.

## Guardrails
- Single machine, single instance; service is stopped and coordinator-owned.
  Never start/stop/restart the service; never touch the 49300 0.5.21 service.
- Use only physical GPU1 only (`CUDA_VISIBLE_DEVICES=1`); run the task's GPU-free check (`mx-smi`) before every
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
