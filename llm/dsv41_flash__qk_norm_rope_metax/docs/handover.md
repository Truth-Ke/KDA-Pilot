# Handover — qk-norm-rope-c550 → KDA-Pilot (2026-12-11)

This is the handover from the Claude/KDA operator session to KDA-Pilot. It
records the task, the session, the current (last known) environment, what is
concluded, what is unfinished, the exact next commands, the evidence paths
and hashes, and the policies a successor must keep. It does not start or
change anything.

## 1. Task, session, GPU

| item | value |
|---|---|
| task | `qk-norm-rope-c550` — DeepSeek-V4.1-Flash W4A8 QK RMSNorm+RoPE family on MetaX C550 |
| operator | Claude Code session, transcript `~/.claude/projects/-home-tk-work-new-data-kda-tasks-qk-norm-rope-c550/cc50be7f-4b11-4490-a1d0-6d4927768e29.jsonl` |
| resume id | `cc50be7f-4b11-4490-a1d0-6d4927768e29` |
| workspace | `/home/tk/work_new/data/kda-tasks/qk-norm-rope-c550` (local); remote `/root/kda-tasks/qk-norm-rope-c550` |
| host | `root@10.140.158.130`, SSH port **49152** (the 49459 container is retired; see the historical-evidence note below) |
| GPU | **GPU2 only**: `CUDA_VISIBLE_DEVICES=2`, `taskset -c 112-127`; `scripts/gpu_guard.sh` before every run; never another GPU |
| KDA | remote `/root/kda` (`kda.py run --platform metax --stage …`); its presence in the new container was **not confirmed** before handover |

## 2. Current state (last known, 2026-12-11 ~17:00)

- **Container**: the previous container (SSH 49459) was lost at ~12:18 and
  replaced; the new container is on SSH **49152**. Its rootfs is temporary:
  `/root/metax_sglang`, `/root/kda-tasks`, the start script and
  `/root/.cache/qk_torch_ext` were lost. The coordinator recreated
  `/root/metax_sglang` and the start script and reports the 0.5.22 baseline
  **healthy at 16:15**; `/root/kda-tasks/qk-norm-rope-c550` was synced by the
  coordinator. At restart: 0 zombies, 8 GPUs present, `/mx-data` models
  present.
- **Service**: the mhcplain window (A/A-1 → E → A/A-2) owned the service on
  all 8 GPUs; its E arm was judged **not activated / not applicable**
  (serving `quant_mode=none`, candidate premise mismatch), and the window is
  closing at handover. The coordinator owns service start/stop (policy §5:
  stop before start, subreaper `SGLANG_USE_SUBREAPER=1` default, pidfile is
  the supervisor, service child via
  `pgrep -f 'python -m sglang.launch_server'`; never kill zombies; never
  restart the container).
- **Our qknorm deployment/patch**: the env-gated patch is **not installed in
  the new container** (it was reverted on the old container before the
  restart; the new tree has never seen it). No `QK_*` env is active in the
  current service. `scripts/e2e_patch.py --apply/--revert` is the only
  integration path.
- **Our GPU work**: no qknorm GPU job is running. `run_005` has **not** been
  run. The last formal operator evidence is `run_004` from the old
  container.
- **Old-container data**: `run_004`, `runs/gate3_20261211/` and the old
  launch logs are valid **historical** evidence, but the old container is
  gone. Per policy §7.9/§7.10, do not mix old-container JIT/cache/cold-warm
  states with new-container runs; treat the new container as a new
  experiment.

## 3. Completed work and conclusions

### 3.1 Gate 0 / Gate 1 (old container, 2026-12-10)

- Deployed QK family (Q RoPE + KV copy + KV weighted RMSNorm+RoPE + paged
  bf16 store, plus the Q-lora norm/quant adjacency) measured from the TP0
  decode trace: **0.667 ms/step = 2.889 % of TPOT** (23.09 ms denominator);
  `docs/gate0.md`, `docs/gate0_trace_decode.{json,md}`.
- Multi-stream check: Q and KV chains do **not** overlap on C550
  (Q RoPE ∩ KV norm+RoPE = 0.000 ms, 96 %+ on stream 13); the
  `compress_ratio in (1,2)` gate excludes 38/40 layers (`deepseek_v4.py`),
  so the serial-chain cost is exposed; `docs/gate0.md` §2b,
  `scripts/trace_streams.py`.
- Gate 1 Amdahl: Δ(S=2) = 1.47 %, Δ(S=3) = 1.96 %; measured operator
  S = 2.92–3.18; `docs/gate1.md`.

### 3.2 candidate_005 / run_004 (old container, formal operator evidence)

The delivered candidate fuses the KV chain (copy + weighted RMSNorm + GPT-J
RoPE + paged bf16 store) into one launch, with a shape guard and an
implementation selector (native C++ at 4096/8192, Triton at 16384):

| shape | deployed | candidate | speedup | regime util |
|---|---:|---:|---:|---:|
| m=4096 (native w2) | 29.08 µs | 9.88 µs | **2.942x** | **70.57 %** |
| m=8192 (native w8) | 55.32 µs | 18.92 µs | **2.924x** | **73.72 %** |
| m=16384 (Triton BM4/w1) | 107.54 µs | 33.87 µs | **3.175x** | **82.37 %** |

Correctness: m=15 decode **bit-identical**; prefill cache/kv ≤2 bf16 ulp
(0.0039/0.0078/0.0156); xq ≤1 LSB; golden + negatives 6/6 + invariants 8/8;
AA ≤0.26 %. Evidence `runs/run_004/{correctness,benchmark}.json`,
`docs/results.md`, `candidates.jsonl`, `benchmark.csv`,
`docs/dispatch_table.md`. Source hash `d625c3d9…`, binary `7d4c98e6…`
(the old container's pin).

### 3.3 Gate 3 e2e (old container, 2026-12-10 23:34 → 2026-12-11 01:35)

Three arms (S0 baseline GSP ×3, A/A GSP ×7 + prefill seeds 2–5, S5 full ON
GSP ×4 + prefill seeds 2–5); one service start per arm, stop + `mx-smi`
between arms. **Result: NOT DEMONSTRATED (negative)**:

- The GSP arm **never activated the candidate**: the server-side first
  prefill chunk is **8368 tokens**, not in the allowlist
  `{4096,8192,16384}`; `grep -c qk_kv_cxx /proc/<pid>/maps` = 0.
- The native path was unreachable from the deployed call site:
  `get_swa_out_cache_loc` returns `swa_loc` **int32**, the native dispatch
  required int64; when the guard did hit, the Triton path ran.
- The only clean metric (prefill TTFT, paired by seed) was **+0.70 %**
  inside a −0.71…+7.26 % band; the GSP TPOT deltas (median +5.87 %) were
  service-level drift (candidate inactive); the prefill E2E/throughput
  deltas (+51 %/+108 %) were baseline queueing artifacts (identical token
  counts, similar TTFT/TPOT).
- Evidence: `docs/gate3_result.md`, `runs/gate3_20261211/` (23 logs +
  `analysis.txt`); per-arm metrics in that document.

### 3.4 Other completed work

- **Official mcoplib-0.4.15 comparison** (`docs/hardware_utilization.md`
  §7): `fused_rms_norm_rope` covers Q+KV norm+RoPE in place but always
  normalizes Q (V4.1 `q_head_norm=False`), rounds in fp32 after RoPE (the
  deployed chain rounds before RoPE), and has no bf16 paged store (only an
  FP8 UE8M0 576-byte MLA writer). Not a drop-in; no GPU timing (different
  work). Its 64-bit shuffle mask and the `fused_q_norm_rope_fast_kernel`
  (`kWarp=64`, `kLPH=8`) informed our native design.
- **McFlashInfer comparison** (`docs/hardware_utilization.md` §8): clone
  `norm.cuh` uses `warp_size=32`; the installed Metax build uses
  `kWarpSize=64` (`RMSNormKernelOptimizedDynamic<false,8u,64u>`); 16-byte
  `vec_t`, `cvt_pk_f32tobf16`, cp.async/predicated b128/LDS_TRANS/swizzle
  reviewed; only the 16-byte vectorization was adopted (16 B is already our
  max).
- **A5/C6/D.1 probe** (`§9`, `scripts/probe_cvt_pk.py`,
  `csrc/kv_norm_rope_store_cvtpk.cu`): the packed fp32→bf16 builtin is
  RNE (0 mismatches on 1,048,576 random pairs and 262,144 exact ties), the
  full kernel is bit-identical to the pinned native at m=15/4096/8192/16384,
  but performance is neutral (Δ −0.8…+1.6 %) → not adopted.
- **Quant-fusion audit** (`docs/gate0_quant_fusion.md`,
  `docs/quant_fusion_lens.md`): routed-MoE SiLU+INT8 quant has f =
  0.66–0.87 %, S = 2.2 → standalone bound 0.36–0.48 % < 1 % →
  **REJECT standalone**; no kernel written.
- **KDA experience report** `docs/kda_experience.md` (493 lines; 23 cases).

### 3.5 Activation fixes prepared for the next window (CPU-only, not yet run)

- Native kernel templated on the loc index type → accepts **int32 or
  int64** `swa_loc`; `_CXX_SHAPES = {4096:2, 8192:8, 8368:8}`; the sweep
  includes the representative service shapes 2464/3336/6505/7337/8368;
  `QK_CAND_DEBUG=1` prints one activation line; `QK_CAND_STATS=1` counts
  `hit_cxx`/`hit_triton`/`fallback_guard` per m (first occurrence + a
  512-call summary).
- 64-bit shuffle mask fix: `__shfl_xor_sync(0xffffffffffffffffull, …)` in
  `csrc/kv_norm_rope_store.cu` (the previous 32-bit mask passed run_004 but
  violates the 64-lane wave contract; **must be revalidated**).
- `scripts/mem_snapshot.sh` and a call in `scripts/remote_kda.sh`; SSH port
  49152; `scripts/e2e_patch.py` ready; run_005 commands/hashes in
  `docs/run_005_prep.md`.

## 4. Unfinished work and exact next steps

### 4.1 First GPU2 action after the mhcplain window closes (coordinator `go`)

1. Read-only checks on 49152: `ACTION=status` (supervisor + zombies),
   `pgrep -f 'python -m sglang.launch_server'`, `mx-smi --show-process`;
   verify `/root/kda/scripts/kda.py` exists. If KDA is missing, report to
   the coordinator — do not self-deploy.
2. `bash scripts/mem_snapshot.sh`; `DEVICE=2 bash scripts/gpu_guard.sh`
   (GPU2 0 %, no process, no stacking).
3. Run `run_005` (the build will recompile the extension; the cache was
   lost):

```bash
cd /root/kda-tasks/qk-norm-rope-c550
ENV="TASKSET=112-127 DEVICE=2 CANDIDATE_ID=candidate_006 \
QK_CAND_KV_IMPL=auto \
QK_CAND_ALLOWED_M_KV=2464,3336,4096,6505,7337,8192,8368,16384 \
QK_CAND_ALLOWED_M_QLORA=none"
env $ENV bash scripts/remote_kda.sh build run_005
env $ENV bash scripts/remote_kda.sh validate run_005
env $ENV bash scripts/remote_kda.sh benchmark run_005
```

4. Re-pin the new source/binary hashes for the new container, regenerate
   `docs/dispatch_table.md`, update `candidates.jsonl`, `benchmark.csv`,
   `STATUS.md`. The old pin `d625c3d9…` / dispatch table belong to the old
   container.
5. Decide the final guard from the measured table: 8368 only if its
   operator speedup is positive; enable `[2048,16384]` only if the
   representative range shapes (2464/3336/6505/7337) are correct and
   non-regressing. 1024 and decode/verify stay on the deployed kernels.

### 4.2 Gate 3 retry (after run_005 and a coordinator window)

Use `docs/gate3_request_candidate_005b.md`:

- Arms **OFF1 → ON → OFF2** (≥3 fresh rounds each; A/A band = OFF1 vs
  OFF2), one service start per arm, stop + `mx-smi` between arms.
- Primary: token-identical prefill TTFT (`--random-input-len 8192
  --random-output-len 1`, concurrency 1, seeds 2–5, paired). The server
  serves ~3776–4443 tokens per prompt, split into ≤~2576-token batches, so
  this arm requires the range guard; the GSP script remains a secondary
  short retry with the 8368 guard.
- Per-arm activation preflight (policy §12 / file §2.1–2.4): baseline zero
  hits, candidate hits with the expected shapes, via `QK_CAND_DEBUG`/
  `QK_CAND_STATS` and the service child's `/proc/<pid>/maps` (pidfile is
  the subreaper supervisor; find the child with
  `pgrep -f 'python -m sglang.launch_server'`). Unactivated arm = invalid.
- Evidence contract §7: freeze manifest, normalized rows, per-request
  records (`--output-details --output-file`), real spec-decode acceptance,
  cache/JIT fields, OFF-ON-OFF, post-timing dispatch/trace proof.
- §7.9 cold/warm and §7.10 JIT: each arm gets a discarded, workload-equal
  warmup round; confirm no `took ... to compile after serving started` in
  the measured rounds; compare OFF/ON at the same JIT state (bracket helps).
- §8 NUMA/OOM: no `--membind`; record the snapshot; monitor `numastat -m`/
  `-p`; stop if a node's headroom is <10 % or dmesg oom-kill appears.
- Acceptance: e2e improvement ≥0.5 % above the paired band + QA
  equivalence; operator-level evidence stands if the e2e is negative.

### 4.3 Deferred operator directions

Q RoPE + KV chain in one launch (needs the pool call site to plumb `q`),
the Q-lora norm+quant serving hook (wq_b input), PDL for launch-bound
decode/verify shapes.

## 5. Key files, evidence, hashes

| path | content |
|---|---|
| `STATUS.md` | gate ledger, decisions, current state |
| `docs/results.md` | operator result and Gate 3 outcome |
| `docs/gate3_result.md` | Gate 3 arms, metrics, findings, rollback |
| `docs/gate3_request_candidate_005b.md` | the next e2e request (activation/coverage/evidence contract) |
| `docs/run_005_prep.md` | run_005 commands, hash list, memory notes |
| `docs/hardware_utilization.md` | profiling + mcoplib/McFlashInfer/A5-C6-D.1 comparisons |
| `docs/kda_experience.md` | KDA experience (493 lines, 23 cases) |
| `docs/quant_fusion_lens.md`, `docs/gate0_quant_fusion.md` | W4A8 fusion audit |
| `runs/run_004/` | formal operator evidence (old container) |
| `runs/gate3_20261211/` | Gate 3 logs + `analysis.txt` (old container) |
| `src/candidate.py`, `csrc/kv_norm_rope_store.cu`, `csrc/kv_cxx.py` | candidate + native kernel |
| `eval/{cases,reference,deployed,validate,benchmark}.py` | harness |
| `scripts/{remote_kda,gpu_guard,mem_snapshot,e2e_patch,gate3_analyze,dispatch_table,record_candidate}.py|sh` | tooling |

Hashes (current local tree, before run_005):

- run_004 (old container) source `d625c3d9234368b8eed24aac7f058fa5b08aae0ad5b973c1a1b8d1b17a9a9355`,
  binary `7d4c98e665694f80ce6ba297b42fb4bf631f2ffeef405957cb2d2fc07eb63527`.
- Current source set combined `e8529c512cb9a583a85b380d06ed00c209c9083d1da21f329950848e870c31e2`
  (10 files; list in `docs/run_005_prep.md`), including
  `src/candidate.py 27edb68d…`, `csrc/kv_norm_rope_store.cu 8f3fcc8d…`.
- The build stage recomputes and pins the new hashes on the new container.

## 6. Risks and prohibitions

1. **Activation policy §12** (`data/e2e_activation_and_coverage.md`
   §2.1–2.5): activation plan + coverage table before every e2e; baseline
   zero hits, candidate expected hits; unactivated arm = invalid; check
   call-site reachability (mhcplain's E lesson: operator harness ≠ serving
   dispatch).
2. **§7.9 cold/warm**: same `CACHE_FLUSH`, warmup count, seed, concurrency
   and rounds across arms; discard the first warmup round per arm with the
   same rule; never compare cold baseline vs warm candidate.
3. **§7.10 JIT**: `--skip-server-warmup` does not compile kernels; the
   first serving requests trigger compile lines; run a discarded,
   workload-equal warmup round per arm, confirm no compile in measured
   rounds, and compare OFF/ON at the same JIT state (the bracketed OFF2 is
   the warm baseline).
4. **§8 NUMA/OOM**: never `numactl --membind`; record the memory snapshot;
   watch `numastat`; stop at <10 % node headroom or dmesg oom-kill; after a
   host OOM audit container/49300/zombies/GPU/tree before any recovery.
5. **§5/§5.1a lifecycle**: stop before every start; pidfile is the
   supervisor; service child via pgrep; do not `kill -0`/`kill` a `Z` pid;
   never kill zombies; never restart the container; record `== zombies ==`.
6. **49300** runs the 0.5.21 service of another user — never touch it.
7. **Container ephemerality**: the new rootfs is temporary; `/root/kda`,
   `/root/metax_sglang`, `/root/kda-tasks` and the extension cache can
   disappear. Keep evidence local; re-sync and re-pin after any restart.
8. **Single-instance scope**: no PD/CP/DCP/disaggregation; no vendor binary
   patching; no new experiments beyond the prepared run_005 and the
   coordinator-approved e2e.

## 7. Resume / acceptance suggestion for KDA-Pilot

Read `STATUS.md` → this file → `docs/run_005_prep.md` →
`docs/gate3_request_candidate_005b.md` → `docs/gate3_result.md`. Confirm
the container state (49152, baseline healthy, `/root/kda` present). Run
`run_005` exactly as in §4.1 and let the operator gates decide the candidate
(util is no longer a standalone veto; per-shape speedup and no-regression
matter). Only then request the e2e retry window with the §4.2 arms; use the
§7 evidence contract and the §7.9/§7.10/§12/§5/§8 policies. Accept the
candidate e2e only if the paired improvement is ≥0.5 % above the A/A band
and QA is equivalent; otherwise record the negative result and move to the
deferred directions. Do not merge old-container numbers with new-container
runs.
