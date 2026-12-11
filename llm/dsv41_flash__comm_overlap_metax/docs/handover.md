# Handover — comm-overlap-c550 (Claude → KDA-Pilot)

Handover date: 2026-12-11 (final action of the Claude session; no new experiments
started for this document). This task is being handed to KDA-Pilot as the
Claude-side KDA installation is uninstalled. Everything below is from the
session record and the local workspace; measured numbers that came from the
**old container** are marked as such and are void for acceptance until
re-validated on the new baseline (policy §7.1).

## 1. Identity, session, GPU

- **Task**: `comm-overlap-c550` — reduce exposed MCCL AllReduce time in decode,
  single-instance TP8, MetaX C550, SGLang 0.5.22, DeepSeek-V4.1-Flash
  W4A8-PerChannel, DSpark speculative decode.
- **Session / resume id**: `361f12f1-755a-4baa-8ad7-3aa7a393f1e3`
  (Claude Code session transcript under
  `~/.claude/projects/-home-tk-work-new-data-kda-tasks-comm-overlap-c550/`).
- **GPU ownership (binding when windows resume)**: this session owned **GPU6
  only** (`CUDA_VISIBLE_DEVICES=6`, `taskset -c 176-191`), `mx-smi` check
  before every run, never another GPU, never stack processes. During the
  handover the 8 GPUs are held by the mhcplain window; this session did no GPU
  work. KDA-Pilot must get its own GPU/slot assignment from the coordinator.
- **Scope (binding)**: single-instance only; no PD disaggregation, no CP/DCP,
  no mooncake; deployed args `dcp_size=1`, `attn_cp_size=1`,
  `moe_a2a_backend='none'`.

## 2. Current state at handover

- **Container**: new container at `root@10.140.158.130 -p 49152` (key
  `/home/tk/.ssh/id_rsa_metax`), hostname
  `kezengxiang-muxi-dsv41-flash-w4a8-8card5-copy-worker-0`, kernel 5.15, 256
  CPUs, 755 GB RAM (298 GB available at the 16:xx check). The pre-restart
  container is **deprecated and unreachable**; never use it. Port
  49300 and its 0.5.21 service are **not ours and must not be touched**.
- **0.5.22 baseline**: restored and healthy as of 16:15 (coordinator). At the
  time of writing the service is running under the **mhcplain window**
  (A/A-1 → E → A/A-2) and occupies all 8 GPUs. This session did not start,
  stop or signal it; the coordinator/mhcplain manage it. mhcplain was told to
  `ACTION=stop` → `e2e_patch --revert` before writing its own handover.
- **Deployment/patch state**: `/root/metax_sglang` was redeployed by the
  coordinator from the local release/v0.5.22 worktree; the patched entry
  `/root/metax_sglang_start_0522.sh` is present (15:49) and contains the
  subreaper/zombie fixes (`SGLANG_USE_SUBREAPER`, zombie handling) with no
  `numactl --membind`. Our remote workspace
  `/root/kda-tasks/comm-overlap-c550` was re-synced from local (7.8 MB; key
  file hashes verified equal). **No vendor binary, installed wheel or service
  env was modified by this task.** The candidate kernels are workspace-only
  and not integrated into the model path; `src/comm_dispatch.py` is default
  OFF with an empty allowlist.
- **Old-container data is void for acceptance.** The Gate 0/1 trace
  (`/tmp/dsv41-0522/profile-stage-cand`, captured 2026-12-10 14:20–14:21), all
  C3/C6 benchmark numbers and the mcoplib version checks were produced in the
  old container/rootfs. They remain useful as history and methodology, but
  policy §7.1 says a restart is a new experiment: re-measure on the new
  baseline before any decision.
- **No Gate 3 arm has been run by this task**; the Gate 3 windows so far were
  owned by kda-qknorm and idxmask. No e2e pass/fail exists for any candidate.

## 3. Completed work and conclusions

### 3.1 Gates (old container, to be re-validated)

- Gate 0 **PASS** (old container): 90 MCCL AllReduce calls/step = 7 DRAFT + 83
  VERIFY; exposed **2.145 ms/step at bs=15** (9.29% of the 23.09 ms TPOT) and
  **0.878 ms/step at bs=1**; hidden 0.000 ms; multi-stream switch engaged but
  covering no collective. The coordinator's earlier "DRAFT 6.4 ms/step / 81.3%"
  was a profiler-attach artifact; steady DRAFT is 0.20 ms/step, VERIFY
  1.94 ms/step. Raw MCCL sums in the DECODE file were 72% prefill.
- Gate 1 **PASS** (old container): f = 9.29% (primary) / 7.06% (conservative).
- Evidence: `docs/gate0.md`, `docs/gate1.md`, `analysis/stage_steps_cand.json`,
  `analysis/tp0_decode_exposure.json`, `eval/stage_steps.py`,
  `eval/trace_exposure.py`.

### 3.2 Candidates (operator work)

- **C3 MCCL runtime knobs — REJECTED (measured).** Deployed MCCL at 153,600 B
  is 15.17–15.18 µs (58.6–58.7% of the 8.9 µs launch floor). 22 variants
  (LL/LL128, Ring/Tree, LL buffers 256/512 KiB, file tuning, RING_TP8_MODE,
  cacheable-P2P, P2P channels, chunk/transfer size, link sync, Simple, FC
  block counts) tie at 15.14–15.22 µs. MCCL debug prints `153600 FC Simple 8`
  in every case; `MCCL_PROTO` and the tuning table are parsed but do not
  override the selection. `MCCL_PROTO=LL`/`LL_BUFFSIZE=1 MiB` hang in
  `mxkwCreateQueueBlock` ioctl timeouts. A **false positive was caught**:
  `MCCL_FC_MAX_BLOCKS=64` timed 8.63 µs but `-c 1` reports 72/59 wrong
  (repeat 80/62; base control 0) → rejected.
- **C6 two-stage custom AllReduce — REJECTED (measured).** Workspace port of
  the MACA SDK vLLM custom allreduce (non-NVLink dispatch patched to two-stage
  reduce-scatter + all-gather) with a leader-block barrier: correctness PASS
  (exact sum 36), **23.5–23.8 µs graph at 153,600 B = 37.9% util, 0.646x**.
  Barrier-only 128 B = 21.1 µs; data phase ~2.5 µs (~107 GB/s, ~96% of the
  C550 fabric fair share). Precise blocker: the two cross-PCIe barriers cost
  ~21 µs; MCCL's 15.17 µs kernel uses hardware queue blocks
  (`mxkwCreateQueueBlock`, ioctl type 21) that a user kernel cannot program.
- **C6 one-shot — BUILT + COMPILED, NOT MEASURED.** `cross_device_reduce_oneshot`
  (one-sided readiness, direct allgather+reduce, double-buffered inputs
  replacing the end barrier). Build `BUILD_OK`, `meta_size` 3968 B, device
  stubs for world sizes 4/6/8; probe `--mode oneshot`. Predicted 15–21 µs
  depending on one-way publication latency (breaks even with MCCL at ~15.3 µs;
  70% floor needs ~2.7 µs one-way latency). It needs an 8-rank TP8 slot.
- **C7 boundary epilogue fusion — Gate 0/1 PASS, kernel NOT built.** One kernel
  for AR + mHC post + HC-pre stats + HC-pre/norm (+ int8 quant). Measured
  deployed chain at bs=15 VERIFY: AR 23.36 µs + post 6.24 + stats 13.36 +
  fuse 30.09 + quant 4.85 = **78.08 µs/call**; per step AR 1.507 ms + chain
  3.396 ms = **4.903 ms/step, f = 21.2%**. Under the relaxed acceptance rule
  the e2e bar is **K_fused ≤ 76.2 µs (0.5%)**, 65.2 µs (3.5%). The shipping
  source already fuses this chain for Blackwell TP4 (`all_reduce_mhc_norm`,
  `deepseek_v4.py:2544-2578`) but the Python gate requires
  `tp_size == attn_tp_size == 4`, so it is unreachable on C550 TP8. Build
  order and stop conditions are in `docs/c7_gate01.md` §2.3: AR+post stop at
  ≥29.6 µs; full fused stop at ≥76.2 µs; quant only if bitwise-legal. A5
  predicated b128 store design (`store_128b_pred` /
  `__builtin_mxc_stg_b128_predicator`, McFlashInfer `cp_async.cuh:200-245`) is
  documented for the output tail.
- **mcoplib official allreduce line — source analysis done, measurement
  pending.** Installed `mcoplib-0.4.15+g28d5782.maca3.9.0.31.torch2.10`
  (dist-info; `__version__` None; build MACA 3.9 vs runtime 3.10 warning).
  `torch.ops.sgl_kernel` has no comm ops; the custom AR lives in
  `sgl_kernel.allreduce` (`meta_size` 3456). `custom_all_reduce.cu/.cuh` is
  the vLLM v0.8.2 port with **no non-NVLink branch** (ws>2 on PCIe launches
  nothing; SGLang's `can_use_custom_all_reduce_with_nvlink` also refuses
  PCIe ws>2). Forcing `full_nvlink=1` routes 153,600 B to
  `cross_device_reduce_1stage` (two barriers + direct reduce over all peers,
  1,075,200 B peer reads); the stock barrier uses volatile flags without
  system fences, so a deadlock is possible. `quick_all_reduce.cu` is entirely
  `#ifdef USE_ROCM` (no installed module) and `mscclpp_allreduce.cu` requires
  MSCCL++/IB/NVLS (not shipped): both **N/A on MACA**. Harness ready:
  `scripts/mcoplib_ar_probe.py` + `scripts/mcoplib_ar_run.sh` (slot-gated,
  process-group timeout, same-day MCCL control), never run.
- **Quant-fusion lens (analysis).** At bs=15 the AllReduce is the head of the
  measured boundary chain; the dependent chain is 2.25× the AR time. Legal
  fusions: norm+int8 quant (contract `absmax/127`, fp32 scale); per-token int8
  quant; SiLU-mul+quant **already deployed** (`silu_and_mul_nomask_quant_nopack`);
  MoE align+quant legal but not adjacent to the AR; **KV dequant N/A**
  (`kv_cache_dtype: bfloat16`). Full analysis:
  `docs/quant_fusion_analysis.md`.

### 3.3 e2e / Gate 3 status

- **No Gate 3 arm by this task.** The 2026-12-10 23:32 window was kda-qknorm's;
  the 2026-12-11 S2 re-test was idxmask's (A/A-1 → S2 → A/A-2, warm 8K GSP).
  This task stayed on standby with no GPU/service actions.
- Acceptance rules (2026-12-10 23:05–23:15): roofline ≥70% is relaxed to a
  reported metric; pass = **e2e ≥0.5%** vs the deployed baseline with QA
  equivalence, under a 90-minute no-operator-improvement rule; baseline =
  `start_0522.sh` as deployed with candidate env OFF, candidate = one switch
  ON, ≥3 rounds per arm, A/A band, one-at-a-time ablation.
- Gate 3 request and evidence contract: `docs/gate3_request.md` (§1 arms,
  §4 OFF-ON-OFF, §5 commands, §9 policy-12 activation/coverage, §10 policy-§7
  evidence contract), `docs/gate3_result.md` (activation evidence, freeze
  manifest, normalized rows), `scripts/freeze_manifest.sh`,
  `scripts/bench_e2e.py --save-requests`, `eval/gate3_compare.py`.
- **Cold/warm and JIT (policy §7.9/§7.10, new).** Cold round = service start
  or `--flush-cache`; warm round = previous prefix cache retained. A/A-1/E/
  A/A-2 must use the same CACHE_FLUSH, warmup counts (8k=15, bs1=2), seed,
  concurrency and rounds; record `cache_report.cache_hit_rate_pct` etc.;
  8k cold hit ~70–72%, bs1 0% on this host; first warm rounds are often still
  cold (196.9→502.2 tok/s learning curve), so drop the first round per arm
  with the same rule; never mix cold/warm in one A/A band. JIT/kernel cache
  (`/root/.cache/sglang/triton` etc.) is separate and per-container; the new
  container is cold on first use. `--skip-server-warmup` does NOT compile JIT;
  serving-time compiles appear as `Triton kernel '<name>' took X s to compile
  after serving started` (new container A/A-1: 32 compiles, 434 new cache
  files in 16:30–16:50). Every service start/arm needs one full-workload
  discarded warmup round and a check for compile lines; a measured round with
  a compile is invalid; OFF and ON arms must have the same JIT state (use the
  middle OFF arm of OFF-ON-OFF as the primary baseline if needed).
- **JIT-cold/steady-state in our operator numbers**: the C6 prototype's first
  call was 1370 µs (cold/profiler attach) vs 21.5 µs steady; all quoted C6
  numbers are warm/steady and 10 collectives per CUDA graph. The Gate 0 trace
  first step contains a profiler-attach stall and was excluded. No e2e
  cold/warm data exists from this task.

## 4. Unfinished work and next steps (exact commands)

Dependencies: a coordinator-announced TP8 slot; a rebuilt baseline on the new
container; KDA-Pilot's GPU assignment. None of the following was run by this
session at handover.

1. **Environment verification (CPU-side, first)**
   ```bash
   cd /root/kda-tasks/comm-overlap-c550
   bash scripts/freeze_manifest.sh runs/gate3/freeze
   # read: sglang HEAD/status, start-script sha256, torch/MACA/mcoplib versions,
   # model config, numactl --hardware, cgroup memory.max, free -g, pressure,
   # numastat -m, membind scans (expect none)
   ```
2. **Re-baseline Gate 0/1 on the new container** (the old trace is void).
   Coordinator captures a fresh `profile_by_stage` trace; re-run
   `eval/stage_steps.py` / `eval/trace_exposure.py` and update
   `docs/gate0.md`/`gate1.md` with the new-state labels.
3. **TP8 slot measurements (when granted)**
   ```bash
   # C6 one-shot (gates the C7 decision; needs integration only for e2e)
   mpirun -np 8 --allow-run-as-root python3 scripts/c6_pcie_ar_probe.py \
     --mode oneshot --sizes 128,153600,1228800 --iters 50 --warmup 10 \
     --graph-iters 10 --num-ctas 4 2>&1 | tee runs/run_dev_mccl/c6_probe/oneshot_ctas4.log
   # C6 two-stage same-day control
   mpirun -np 8 --allow-run-as-root python3 scripts/c6_pcie_ar_probe.py \
     --mode 2stage --sizes 153600 --iters 50 --warmup 10 --graph-iters 10 \
     --num-ctas 4 2>&1 | tee runs/run_dev_mccl/c6_probe/twostage_control.log
   # mcoplib custom AR (as-deployed + forced full_nvlink), with MCCL control
   bash scripts/mcoplib_ar_run.sh --i-have-slot
   ```
   Decision thresholds: AR-only candidate needs **K ≤ 13.9 µs** at 153,600 B
   for 0.5% e2e (accounting for the ~8.1 µs model-graph skew); C7 needs
   **K_fused ≤ 76.2 µs**; C3 and the two-stage C6 are already measured out.
4. **C7 build (only after the slot's sync answer)**: implement fused
   AR+`mhc_post` first, stop at ≥29.6 µs; add stats/fuse/norm, stop at
   ≥76.2 µs; add int8 quant only if bitwise-legal. Integration: registered op
   + exact-payload allowlist in `src/comm_dispatch.py` (default off; allowlist
   empty until per-shape evidence).
5. **Gate 3 (when a candidate passes the operator bar)**: follow
   `docs/gate3_request.md` — freeze manifest, OFF-ON-OFF, cold/warm and JIT
   warmup discipline, activation proof (baseline zero hits / candidate
   expected shape hits, `/proc/<pid>/maps`, `[comm-dispatch]` counters),
   per-request records, post-timing execution proof, QA, and the 0.5% + A/A
   pass rule.
6. **Blockers**: no TP8 slot; C6/C7 not integrated; old-container data void;
   container rootfs ephemeral (remote workspace must be re-synced from the
   local copy if lost).

## 5. Key files, evidence and hashes (local)

Docs: `docs/gate0.md`, `docs/gate1.md`, `docs/results.md`,
`docs/hw_utilization.md`, `docs/quant_fusion_analysis.md`,
`docs/c7_gate01.md`, `docs/gate3_request.md`, `docs/gate3_result.md`,
`docs/kda_experience.md` (379 lines), `docs/process.md` (this handover's
companion), `docs/slot_plan.md`, `docs/dispatch_table.md`,
`docs/roofline.csv`, `STATUS.md` (601 lines), `KDA_ISSUES.md` (28 entries),
`candidates.jsonl` (9 records), `task.yaml`, `AGENT_TASK.md`.

| artifact | sha256 |
|---|---|
| `src/c6/vllm_custom_all_reduce_c550.cuh` | `b2d5ab38d3d14fa4dcacc0c99435351ea0fc75f187e2b16c2a6a8096e4259909` |
| `src/c6/c550_custom_ar.cu` | `7dc5b12947324a975ce437803b6ac2a0e7073bb2dd527c49b4813546fbc4cdd1` |
| `scripts/c6_pcie_ar_probe.py` | `c42a2299816e5effb9252084283f6a39bdc2b8419914bb606d785d169f59ba0e` |
| `scripts/c6_build_only.py` | `210026335dc49369342ca4e35d3f19c72b719687880b825e499630607060e77a` |
| `src/comm_dispatch.py` | `88b5f30c2751c245cfdd59b8c7cb4c3e2b50164dfbf51772f53a0189ccdba6da` |
| `scripts/mcoplib_ar_probe.py` | `af43f70c5df46dfcd7611b4433d574c2b60a31bbe8f4b08fec2a46137579975e` |
| `scripts/mcoplib_ar_run.sh` | `cc3751a85b36769cfaa9e156f0d1c4c0873c8879b9cfe591e8ea5e353b6c8380` |
| `scripts/bench_e2e.py` | `7ea2ffe7e0172ad164e7e2bc79955ab4558b05105a6f5696cce3b767391dd623` |
| `scripts/freeze_manifest.sh` | `1afbe15eda54dd3ad1edc0a664c766c62b0e634ca913366533d95822bdbca4ba` |
| `eval/gate3_compare.py` | `cb8e9aacc9a0bc7e3d3a07a44a04b7ca65c715375ab1ec51f5b84195073adf0c` |
| `eval/shape_coverage.py` | `f81316ea15ac5509b8f399e39e0a86363b0a2d74fe07ec0024faf1224c0c25e2` |
| `eval/prod_trace_adjacency.py` | `d164b515ae2a83c82b244533a652e0c0ed94d1ace52269e31331ef7111bb0c22` |
| `eval/prod_trace_perstep.py` | `0187e6b7a0605ca07ea7f09f39b562fb0aaee14b8ef7e9d1fa8397ab614027e1` |
| `eval/prod_boundary_shapes.py` | `cff2d781e9c66b0725af68d939440b064edf6573cc7090d7bbef0af38feb5cc3` |
| `runs/run_dev_mccl/prod_decode_rank0.trace.json.gz` | `cb7c45a9edd49a7ef4cabc71639a31c1ae0333a1c00b231e3a07441b567d98e7` |

Analysis JSONs: `analysis/stage_steps_cand.json`,
`analysis/tp0_decode_exposure.json`, `analysis/prod_decode_adjacency.json`
(`bb2395db…`), `analysis/prod_decode_perstep.json` (`b769f8c2…`),
`analysis/prod_boundary_shapes.json` (`6a15bd…`). C6 evidence:
`runs/run_dev_mccl/c6_probe/` (prototype outputs, `profile/rank0_c6_trace.json`,
`mxsmi_during_profile.txt`, `build_oneshot.log`). C3 evidence:
`runs/run_dev_mccl/knob_matrix/` + parsed JSONs. Remote workspace:
`/root/kda-tasks/comm-overlap-c550` (resynced 7.8 MB; key hashes verified).

**Evidence lost with the old rootfs**: the host mirror's `evidence/` directory
(26 files, 100 MB of 8-rank traces) and `/tmp/dsv41-0522/` traces. Local
survivors: the production rank0 decode trace, the C6 profile trace, all docs
and analysis JSONs.

## 6. Risks and prohibitions

1. **Service control**: only the coordinator starts/stops the 0.5.22 service;
   this task never did. 49300 and its 0.5.21 service are off-limits.
2. **Policy 12 (activation/coverage)**: every candidate must have an activation
   plan + server-`#new-token` coverage table; baseline zero hits, candidate
   expected-shape hits before timing; an unactivated arm is invalid and its
   metrics must not be used. GSP server chunk is **m=8368**, not the nominal
   8192; the guard forces prefill to MCCL by phase and counts fallbacks.
3. **Policy §7.9 (cold/warm)**: same CACHE_FLUSH/warmup/seed/concurrency/rounds
   across A/A-1/E/A/A-2; record `cache_report` hit rates; 8k cold ~70–72%,
   bs1 0%; drop the first warm round per arm; never mix cold/warm in one A/A
   band.
4. **Policy §7.10 (JIT)**: separate JIT/kernel cache; `--skip-server-warmup`
   does not compile; discard a full-workload warmup round and check for
   `Triton kernel ... took X s to compile after serving started`; a measured
   round with a compile is invalid; OFF and ON arms need the same JIT state
   (use the middle OFF arm of OFF-ON-OFF as the primary baseline if needed).
5. **Policy §8 (memory/NUMA/OOM)**: no `numactl --membind` in service or
   bench (this workspace has none; taskset CPU affinity only); record
   `numactl --hardware`, cgroup `memory.max`, `free -g`, pressure, `numastat
   -m`; during a run monitor `numastat -m`/`-p <server_pid>` and stop at <10%
   single-node headroom; host OOM signs → stop, keep logs, report; after a
   host OOM audit container/0.5.21 (read-only)/zombies/GPU/tree before any
   restart.
6. **Zombie/PID hygiene (policy §5/§5.1a)**: the entry
   `/root/metax_sglang_start_0522.sh` is patched (Z detection, zombie count in
   status, subreaper default `SGLANG_USE_SUBREAPER=1`); pidfile holds the
   **supervisor** PID, the service is its child (`pgrep -f 'python -m
   sglang.launch_server'`); stop before start; never `kill -0`/`kill` a `Z`
   pid; never kill zombies; never restart the container; fallback
   `SGLANG_USE_SUBREAPER=0 ACTION=start ...` and record it. The source-tree
   copy is unpatched — use the root entry only.
7. **Container ephemerality**: the new rootfs is temporary; `/root/metax_sglang`,
   `/root/kda-tasks` and the start script were lost once. The local workspace
   is the source of truth; re-sync after any container change and re-run
   `freeze_manifest.sh`.
8. **No vendor patching**; candidate code lives in the workspace. **No
   fabricated evidence**; old-container numbers must be labeled and
   re-validated.
9. **Single-instance only**; no PD/CP/DCP/disaggregation/mooncake.

## 7. KDA-Pilot resume and acceptance suggestions

1. Read in this order: `STATUS.md` → this handover → `docs/process.md` →
   `docs/gate3_request.md` → `docs/c7_gate01.md` → `docs/results.md` →
   `KDA_ISSUES.md` → `candidates.jsonl`. The session resume id is in §1.
2. Do not inherit old-container numbers: the first action on the new baseline
   is `freeze_manifest.sh`, then a fresh Gate 0/1 trace analysis; update the
   gate docs with the new-state label.
3. Ask the coordinator for a TP8 slot; keep the GPU6-only style ownership
   until reassigned. Run the C6 one-shot and mcoplib probes exactly as in §4;
   compare to the same-day MCCL control; use the decision thresholds
   (AR-only K ≤ 13.9 µs; C7 K_fused ≤ 76.2 µs).
4. Only integrate C6/C7 after the operator bar; then follow the Gate 3
   evidence contract (freeze, OFF-ON-OFF, activation proof, cold/warm and JIT
   discipline, per-request records, post-timing execution proof, QA).
5. Acceptance remains: e2e ≥0.5% above the paired A/A band with QA
   equivalence; roofline util is reported, not a veto. Do not promote a
   candidate on operator numbers alone.
6. If the remote workspace is missing, re-create it from the local copy
   (`tar` over ssh to `/root/kda-tasks/comm-overlap-c550`) and verify the
   hashes in §5 before any run.
