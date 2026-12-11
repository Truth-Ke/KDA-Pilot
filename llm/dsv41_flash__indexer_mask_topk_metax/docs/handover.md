# Handover — indexer-mask-topk-c550 → KDA-Pilot

Written 2026-12-11 (final action of the Claude-side operator session; no new
experiments were started). The local workspace is the source of truth:

- **Task**: `indexer-mask-topk-c550`
- **Workspace**: `/home/tk/work_new/data/kda-tasks/indexer-mask-topk-c550`
- **Session / resume id**:
  `9ef60146-75bf-4c0f-99aa-a6fe91e29998`
  (transcript:
  `/home/tk/.claude/projects/-home-tk-work-new-data-kda-tasks-indexer-mask-topk-c550/9ef60146-75bf-4c0f-99aa-a6fe91e29998.jsonl`)
- **GPU**: physical GPU 4 (`MACA_VISIBLE_DEVICES=4`, logical 0),
  `taskset -c 144-159` for GPU4 development runs.
- **Remote host**: `root@10.140.158.130 -p 49152` (key
  `/home/tk/.ssh/id_rsa_metax`); port 49459 is **deprecated** (old container
  restarted 2026-12-11, ephemeral rootfs). Service is
  `127.0.0.1:30000` on the host; port 49300 runs the 0.5.21 service and is
  **out of bounds for everyone**.

## 1. Current state at handover

- **Container**: new container on port 49152; rootfs is temporary.
  `/root/metax_sglang` and `start_0522.sh` were rebuilt by the coordinator
  from the local `release/v0.5.22` worktree; the 0.5.22 baseline is healthy
  (16:15). The old container's `/root/kda-tasks` and `/tmp` artifacts are
  **gone**; the remote task workspace must be re-synced from this local
  workspace.
- **Service**: at handover the 8 GPUs are owned by the **mhcplain** window
  (A/A-1 -> E -> A/A-2); that session stops the service and reverts its patch.
  This session has no service role and made no service call after its own
  window closed. Do not start/stop/signal the service outside an announced
  window where you are the executor; never touch 49300.
- **Deployment/patch state**: the new tree is a fresh `release/v0.5.22`
  deployment. **Our patch `docs/patches/0001-dsv4-jit-candidate-topk.patch`
  may not be re-applied.** Verify before trusting any candidate flag:
  `sha256sum` of the four files against `docs/patches/0001-hashes.txt`
  (candidate_blocks `d96e5cda...e91c7af`, dense_blocks `fa932837...393ac5`,
  environ `5bf8909b...cd735`, toolchain `48a7241a...91bcd`) or re-apply the
  patch. The subreaper supervisor
  (`/root/kda-tasks/tools/subreaper_exec.py`, sha
  `aab6d454...` on the old container) was in the lost rootfs — confirm it was
  re-provisioned before relying on the §14 lifecycle (pidfile = supervisor).
- **Old-container data is invalid for new comparisons**: the S2 recheck raw
  bench JSONs were copied locally and remain valid evidence; the profiler
  traces (`/tmp/gate3b_s2_profile/`) and the remote `runs/gate3b/` copies are
  lost. Do not merge old-container timings with new-container runs — a new
  container/date/restart is a new experiment (policy §7.1).
- **No experiment is running from this session**; all files are local and
  consistent.

## 2. Completed work and conclusions

### 2.1 Gate 0 / Gate 1 (production trace, 2026-12-10)

- In-scope decode chain: **0.554 ms/step** on a 60-row production VERIFY
  shape (captured `lmax = 1,000,448`, actual lens ~8K): consumer mask
  `_mask_candidate_scores_kernel` 4×48.7 = 194.8 µs, block maxima 58.3,
  publish keep 5.6, native token top-k 5×19.0 = 94.8, torch block top-k
  `mbtopk` 200.5. The trace showed **4 mask calls/step, not 2** as the task
  text said. Evidence: `docs/gate0.md`, `runs/run_dev_gate0/gate0_chain.json`.
- Gate 1 passed marginally; the report's Amdahl formula was wrong (negative
  Δ) and was corrected to `Δ = f·(1−1/S)` (`docs/gate1.md`).

### 2.2 Accepted operators (all exact, default OFF where relevant)

- coverage-guard mask 5.87x (80.9% of launch floor); exact native C++ mask
  21.8 µs (96.5%, 7.7x); two-pass block selection 2.23x (103.5%).
- JIT top-k call-site chain (`SGLANG_OPT_DSV4_CAND_TOPK_JIT`, default OFF):
  decode select 4.06x, prefill publish 1.96x, dense consume 3.4–4.9x;
  ids/kept values identical including ties, NaN rows, zero-length rows and
  the 1M captured width. Evidence: `runs/run_dev_stopwindow/check_jit_*.json`,
  `docs/results.md`.
- Token top-k v1→v2 (`SGLANG_OPT_DSV4_TOKEN_TOPK_V2`, default OFF):
  full-shape equivalence `all_pass=true`
  (`runs/run_dev_stopwindow/check_token_topk_v2.json`; guard 7/7); CUDA-graph
  delta 30–127 µs/step at 8K–128K, 1.27–1.47x per call
  (`token_topk_graph.json`). v2 is exact where the v1 AOT is not at extreme
  quant ties (131072, `debug_v2_ties.json`); v2 emits duplicate slots on
  all-NaN rows (out of contract, recorded).
- Fused block-select prototype (2 kernels, nv radix template): exact,
  80.8/82.2/108.5/182.3/292.2 µs at 8K/16K/32K/64K/128K vs deployed
  756/759/714/753/836; **not integrated** (`src/fused_block_select.py`,
  `check_fused_select.json`).
- `fast_topk` (mcoplib, k=2048) chain H2/H3: 12.2x/12.1x/7.9x/7.1x/5.2x vs
  deployed at 8K–128K, 61.8 µs launch floor; **not integrated**; mutually
  exclusive with S1 (`fast_topk_select.json`, `fast_topk_skipshort.json`,
  `probe_fast_topk.json`).

### 2.3 Gate 3 e2e (old container, now historical)

- **Window 2 (2026-12-11 01:45–04:15)**: A/A-1 cold 180.3/188.3/181.2 tok/s,
  warm 461.6/431.1/456.8. S2 warm 474.6/468.4/478.6 = **+4.77% paired
  throughput, +8.39% TPOT** (cold auxiliary −0.46%). S1
  (`CAND_TOPK_JIT=1`) **crashed the service** (memory-handle/VMM exhaustion,
  prefill MoE `torch.empty` -> CUDA driver error; 131.1 tok/s cold round,
  −27.3%); S1+S2 skipped. Evidence: `runs/gate3/analysis/`
  (`8k_*_{r,w}*.json`, `crash_trace.txt`), `STATUS.md` §12,
  `docs/results.md` §12.
- **S2 recheck (2026-12-11 10:10–11:10, OFF-ON-OFF + A/A-2)**: warm rounds
  A/A-1 186.4/469.3/471.4, S2 201.2/403.4/464.6, A/A-2 186.4/477.5/428.6
  tok/s. With the first round discarded: S2 vs A/A-1 paired median
  **−7.75%**; A/A-2 vs A/A-1 band **[−9.09%, +1.75%]**. S2 is **NOT
  confirmed** (fails >=+0.5% and the band; TPOT also negative). candidate_030
  (the window-2 keep) is **superseded by candidate_032 (`reject`)**; the flag
  stays default OFF. Evidence: `runs/gate3b/` (`8k_*_w*.json`,
  `analysis_warm.txt`, `verdict_w2w3.txt`, `activation_s2.json`,
  `activation_aa2.json`), `STATUS.md` §13, `docs/results.md` §13.
- **Activation proofs**: S2 arm env `TOKEN_TOPK_V2=1` + a tiny-request
  `/start_profile` trace containing the v2 JIT kernel
  `sglang::topk_mode_1::topk_main_kernel<false,2,(TopKMode)1>`
  (`topk_v2.cuh:574`) 9 times; A/A-2 env both 0 and the launch log with 0 v2
  JIT build/load lines (baseline zero hits).
- **Caveat**: the recheck's A/A-2 arm swung −9.09% at w3, so 3-round warm
  noise swamps the operator-level bound; a sub-percent candidate cannot be
  confirmed with this protocol at this round count. The window-2 +4.77% was
  cache/order drift, not a reproducible gain.

### 2.4 New direction (not finished): 5→1 mask+select fusion

- Gate 0/1 (`docs/fusion_gate01.md`): the report's "5 roles" are **12
  launches/step** (553.9 µs/step). Only **F1** (source-side maxima + block
  top-k + keep, 3 launches) can legally become one pure-Triton per-row kernel;
  F2 (consumer mask + AOT native top-k) needs replacing mcoplib; F3 (all five
  roles in one kernel) is not legal (different layers/tensors). E2E bound:
  whole chain ceiling 2.52% of TPOT; F1 absolute 1.20%, realistic **0.84%**
  (fused 80.8 µs prototype) — passes the 0.5% bar; stop if the fused 8K time
  exceeds ~155 µs.
- Implemented but **not GPU-tested**: `src/fused_select_1k.py` — one program
  per row, length-bounded block max recomputed in each streaming pass (no
  keys scratch buffer; 2-kernel prototype needed 30 MB), 4×256-bin
  `tl.histogram` + reverse-cumsum, ids+keep in the same kernel, k≤2048.
  Checker `src/check_fused_select_1k.py` (correctness + 20-call
  allocation/reserved growth sampling; small shapes first per the S1 lesson).
  Both pass `py_compile`; no GPU run (blocked by the container restart and the
  mhcplain window).

## 3. Unfinished / next steps (exact commands, dependencies, blockers)

Order after the mhcplain window closes and the coordinator grants access:

1. **Re-sync the workspace** (the remote copy was lost with the old rootfs):
   `rsync -az --exclude runs/ /home/tk/work_new/data/kda-tasks/indexer-mask-topk-c550/ root@10.140.158.130:/root/kda-tasks/indexer-mask-topk-c550/ -e 'ssh -p 49152 -i /home/tk/.ssh/id_rsa_metax'`
   (or tar+ssh as in `scripts/run_remote.sh`).
2. **Verify the redeployed tree**: `sha256sum` the four files vs
   `docs/patches/0001-hashes.txt`; if they differ, re-apply
   `docs/patches/0001-dsv4-jit-candidate-topk.patch` and re-check. Confirm
   `environ.py` has `SGLANG_OPT_DSV4_CAND_TOPK_JIT=False` and
   `SGLANG_OPT_DSV4_TOKEN_TOPK_V2=False` (the patch adds both; the baseline
   deployment may not have them).
3. **Lifecycle**: confirm `/root/kda-tasks/tools/subreaper_exec.py` exists and
   `start_0522.sh` defaults `SGLANG_USE_SUBREAPER=1`; record the new start
   script sha256. If missing, the §14/§5.1a rules do not apply — record the
   deviation.
4. **Memory/NUMA pre-flight (policy §8)**: run
   `python3 scripts/gate3_freeze.py runs/<win> --phase pre --log <launch log>`
   on the host; confirm cgroup/node headroom for 8 ranks (~100+ GB/rank).
5. **GPU4 validation of the 1-kernel fusion** (service stopped, GPU4 free,
   no other session on GPU4):
   `MACA_VISIBLE_DEVICES=4 taskset -c 144-159 /opt/conda/bin/python3 -m src.check_fused_select_1k`
   (run from the task workspace; writes
   `runs/run_dev_stopwindow/check_fused_select_1k.json`). Acceptance: all
   ids/keep/value cases pass and `max_alloc_delta_mb` /
   `max_reserved_delta_mb` are ~0. If it fails, fix the kernel; do not go to
   the service.
6. **Graph timing** (GPU4): capture the fused kernel vs the deployed torch
   path at 8K/16K/32K/64K/128K (reuse `src/bench_fused_graph.py` patterns).
   Gate: 8K graph time <=155 µs for the 0.5% bar.
7. **Tree patch** (only after 5–6 pass): add
   `SGLANG_OPT_DSV4_FUSED_BLOCK_SELECT` default OFF, a shape guard
   (block_size==8, rows>0, k<=2048, fp32 unit column stride, fallback for
   uncovered tensors), a `_CAND_TOPK_STATS["fused"]` counter, and keep the
   deployed path as fallback. Re-run the full equivalence checker and memory
   sampling on GPU4.
8. **Gate 3 request** under the new evidence contract (§7): freeze manifest,
   normalized `records.jsonl`, per-request records (`--output-details
   --cache-report`), OFF-ON-OFF, post-timing activation trace, NUMA monitor.
   Blockers: a coordinator window (8 GPUs), patched tree verification, and
   the subreaper lifecycle.

## 4. Key files, evidence and hashes

- **State/docs**: `STATUS.md` (§9–§19), `docs/results.md` (§9–§13),
  `task.yaml`, `docs/gate0.md`, `docs/gate1.md`, `docs/dispatch.md`,
  `docs/hardware_utilization.md`, `docs/fusion_gate01.md`,
  `docs/gate3_request.md`, `docs/kda_experience.md`, `docs/process.md`.
- **Candidates**: `candidates.jsonl` (32 records; latest: candidate_032 =
  S2 recheck reject; candidate_031 = S1 crash reject; candidate_030 =
  superseded; 027/028/029 = v1→v2 / fused prototype / fast_topk).
- **Patch**: `docs/patches/0001-dsv4-jit-candidate-topk.patch`,
  `docs/patches/0001-hashes.txt` (candidate_blocks `d96e5cda…`,
  dense_blocks `fa932837…`, environ `5bf8909b…`, toolchain `48a7241a…`).
- **Development evidence**: `runs/run_dev_gate0/` (trace, `gate0_chain.json`,
  `fusion_gate01.txt`), `runs/run_dev_stopwindow/` (`check_jit_*.json`,
  `check_token_topk_v2.json`, `check_fused_select.json`, `fused_graph*.json`,
  `token_topk_graph.json`, `fast_topk_*.json`, `probe_*.json`,
  `kda_cli_probe.txt`).
- **Gate 3 window 2**: `runs/gate3/analysis/` (raw rounds + `crash_trace.txt`).
- **S2 recheck**: `runs/gate3b/` (9 warm JSONs, `analysis_warm.txt`,
  `verdict_w2w3.txt`, `activation_s2.json`, `activation_aa2.json`).
- **Scripts**: `scripts/gate3_bench.sh` (details+cache report+tee),
  `gate3_analyze.py`, `gate3_freeze.py`, `gate3_record.py`,
  `gate3_numastat.py`, `run_remote*.sh`, `stopwindow.sh`, `window_matrix.sh`,
  `remote_kda.sh`, `fetch_trace.sh`.
- **Older hash records**: old start script `383e5ee7...`, old subreaper
  `aab6d454...` (both belong to the lost container; re-record the new ones).

## 5. Risks and prohibitions (binding)

- **Policy 12 activation**: every Gate 3 arm needs a pre-run activation proof:
  baseline zero hits, candidate expected hits on **server-served** shapes
  (#new-token 8398 / bench average 8376.5 for an 8192 request), not the
  benchmark's requested length; an unproven arm is invalid — stop it, never
  use its metrics.
- **§7 evidence contract v2**: freeze manifest (git unavailable on the host:
  version string + per-file sha256), normalized per-arm rows, per-request
  records incl. failures/truncation, OFF-ON-OFF, post-timing candidate
  dispatch/trace, NUMA/memory snapshot. Warm primary, cold auxiliary; same
  cache state; paired A/A band; first warm round discarded.
- **§7.10 JIT**: JIT paths default OFF, shape-guarded, fallback counted; the
  S1 `CAND_TOPK_JIT=1` service crash (VMM/memory-handle exhaustion) is
  unresolved — do not re-propose it for e2e until the prefill memory peak is
  understood and single-GPU memory behavior is validated.
- **§8 host OOM**: no `numactl --membind=<single node>` for service or bench
  (taskset CPU affinity allowed); record `numactl --hardware`,
  cgroup `memory.max`, `free -g`, `/proc/pressure/memory` before the service;
  monitor `numastat -m`/`numastat -p <pid>` and stop at <10% node headroom;
  after a host OOM audit container/49300(read-only)/zombies/GPU/tree before
  restart.
- **Zombies/lifecycle**: never kill zombies; stop before every start; the
  pidfile is the subreaper supervisor, the service child is found with
  `pgrep -f 'python -m sglang.launch_server'`; `ACTION=status` + `ps --ppid`;
  fallback `SGLANG_USE_SUBREAPER=0` only if the supervisor start fails, and
  record it.
- **Container ephemerality**: the rootfs is temporary; every restart loses
  `/root/kda-tasks`, `/tmp` and the deployed tree. Keep all evidence local;
  re-sync after restarts; a new container/date/restart is a new experiment.
- **Service ownership**: only the announced executor may start/stop the
  service inside a window; no other GPU jobs; port 49300 (0.5.21) must never
  be touched; GPU4 only, no process stacking.

## 6. Resume / acceptance advice for KDA-Pilot

1. Re-read `STATUS.md` §12–§19 and `docs/process.md` first; the local
   workspace has everything needed to reproduce.
2. Treat S2 (`TOKEN_TOPK_V2`) as **negative e2e** (candidate_032): it must not
   be proposed again as a gain; the operator-level evidence remains valid and
   the flag stays OFF.
3. Do not re-propose S1 (`CAND_TOPK_JIT`) for serving until its VMM crash is
   understood; the operator evidence is valid but the integration is not.
4. The only open optimization direction with a Gate 1 pass is the 1-kernel
   F1 fusion (`src/fused_select_1k.py`); validate it on GPU4 first (correctness
   + memory), then graph time, then the default-OFF patch, then a Gate 3
   request under the §7 contract.
5. For any new e2e, budget for the warm-round noise seen here (A/A swing up
   to 9%); >=3 rounds with the first discarded is a minimum, not a guarantee.
   A sub-percent candidate needs more rounds or a bigger workload.
6. Re-verify the tree hash/patch state before trusting any candidate flag;
   the new container is a fresh `release/v0.5.22` deployment.
