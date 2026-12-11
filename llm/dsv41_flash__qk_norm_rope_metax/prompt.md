# KDA-Pilot task: dsv41_flash__qk_norm_rope_metax (resume from KDA handover)

Target GPU: **MetaX C550** (MACA), GPU2 only. Host `root@10.140.158.130:49152`
(the 49459 container is retired). Model:
`/mx-data/models/DeepSeek-V4.1-Flash-W4A8-PerChannel`.

## Why this task

This task **continues the previous Claude/KDA qk-norm-rope-c550 work** from
its handover, not a new search. Read first, in this order:

1. `docs/handover.md` — current state, conclusions, exact next commands,
   evidence paths, risks.
2. `docs/process.md` — what was tried, failed, and why.
3. `docs/run_005_prep.md` — the exact prepared run_005 plan and hashes.
4. `task.yaml` — activation/shape-coverage/memory policies.
5. `../docs/metax_kernel_optimization_rules.md` and
   `external/MetaX-KernelWiki` / `external/metax-profile-skill`.

The deployed QK family (Q RoPE + KV copy + KV weighted RMSNorm + RoPE + paged
bf16 store) was 0.667 ms/step = 2.889 % of decode TPOT on the old container.
The operator candidate (`solution/candidate.py` + `solution/csrc/`, native
MACA C++ with Triton fallback) reached 2.9× on the guarded prefill shapes.
Gate 3 failed once because the candidate was **not activated** (m=8368 not in
the guard; int32 `swa_loc` unreachable). candidate_006 fixes both: int32/int64
`loc`, `_CXX_SHAPES` adds 8368, 64-bit shuffle mask, sweep adds 8368.

## Immediate job (run_005 on GPU2, service stopped)

The new 49152 container is a fresh rootfs: `/root/metax_sglang` (0.5.22,
release/v0.5.22 + working-tree fixes), `/root/kda-tasks/qk-norm-rope-c550`,
and the start script were redeployed by the coordinator; `/root/.cache` is
cold, so the build recompiles. The TP8 service is currently **stopped**.

Run exactly:

```bash
cd <task worktree>/llm/dsv41_flash__qk_norm_rope_metax
ENV="TASKSET=112-127 DEVICE=2 CANDIDATE_ID=candidate_006 \
QK_CAND_KV_IMPL=auto \
QK_CAND_ALLOWED_M_KV=2464,3336,4096,6505,7337,8192,8368,16384 \
QK_CAND_ALLOWED_M_QLORA=none"
env $ENV bash bench/remote_kda.sh build run_005
env $ENV bash bench/remote_kda.sh validate run_005
env $ENV bash bench/remote_kda.sh benchmark run_005
```

`bench/remote_kda.sh` must use SSH port **49152** and `bench/gpu_guard.sh`
before every stage (GPU2 0 %, no process). Do not touch any other GPU.

run_005 must establish:
1. correctness of int32 **and** int64 `loc`, the 64-bit shuffle mask, and
   shapes 2464/3336/4096/6505/7337/8192/8368/16384 vs the deployed chain
   (decode bit-exact; prefill ≤2 bf16 ulp);
2. per-shape speedup/util for the guarded range; decide the `[2048,16384]`
   range guard;
3. no unguarded regression (1 % band) and the A/A gate;
4. pin new source/binary hashes and update `docs/dispatch_table.md`,
   `candidates.jsonl`, `benchmark.csv`, `STATUS.md`.

## Then integrate into SGLang and run Gate 3

- Apply the env-gated deployment patch with `bench/e2e_patch.py`
  (`--apply` while the service is stopped; `--check` READY; `--revert` at
  the end). Never start/stop the service yourself: the coordinator owns the
  service/window.
- Gate 3 must follow `task.yaml` `deployment_activation` and the coordinator
  policies: baseline arm zero candidate env/hits; candidate arm env ON and
  `QK_CAND_DEBUG=1`/`QK_CAND_STATS=1` hit counters including 8368 and
  in-range prefill chunks; unactivated arm = invalid.
- Cold/warm and JIT rules are binding: same cache regime across arms; one
  unmeasured warmup round per service start; confirm no
  `took ... to compile after serving started` in measured rounds; record
  loadavg, numastat, GPU clocks, cache hit per round. A candidate must beat
  the A/A band by ≥0.5 % e2e to be kept.
- Integration deliverable: the candidate remains default OFF in the deployed
  tree until Gate 3 passes; then keep the env-gated patch and record the
  enabling env.

## Guardrails

- Single machine, single instance, TP8/DP1/EP1; no PD/CP.
- GPU2 only (`CUDA_VISIBLE_DEVICES=2`, taskset 112-127); check `mx-smi`
  before every run.
- No `numactl --membind` (host OOM policy); monitor `memory.current`.
- Never fabricate benchmark/correctness/profiler evidence; keep raw JSONs,
  logs, command lines and hashes under `docs/`/`runs/`.
- Record your full trajectory: commands, outputs, decisions, failures and
  timings in `docs/process.md`; the launcher preserves the agent transcript
  under the run's trajectory directory.

## Definition of done

`run_005` evidence pinned and correct; Gate 3 arms run with activation proof
and paired cold/warm-consistent metrics; either the candidate passes
(≥0.5 % e2e above the A/A band) and stays env-gated in the tree, or the
negative result is recorded with the exact reason and the direction changes.
