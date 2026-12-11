# Process record — qk-norm-rope-c550 (2026-12-10 → 2026-12-11)

A chronological record of decisions, commands, results, failures, fixes and
durations. This is the "how we got here" companion to `docs/handover.md`
and `docs/results.md`; conclusions are in those files. Times are local
(+08:00) as recorded in the session; durations marked "~" are estimates
from tool timestamps, not stopwatch measurements.

## Phase 0 — setup and gates (2026-12-10 ~13:00–15:00)

1. Read `AGENT_TASK.md`, `task.yaml`, report §10.4/§11, KDA docs. Gate 0
   identity from the deployed tree: Q-lora RMSNorm → `per_token_quant_int8`
   → `wq_b` → Q RoPE; KV `contiguous()` → weighted RMSNorm+RoPE →
   `_set_k_bf16_triton_kernel`; V4.1 `q_head_norm=False`, KV bf16.
2. Parsed the coordinator's TP0 decode trace
   (`/tmp/dsv41-0522/profile-stage-cand/`):
   - main-model family **0.667 ms/step = 2.889 % of TPOT** (23.09 ms);
   - Q RoPE 1880 calls/6.319 ms, KV norm+RoPE 1094/3.369 ms, both on
     stream 13; overlap **0.000 ms**; `compress_ratio in (1,2)` excludes
     38/40 layers (`deepseek_v4.py`), so the serial-chain cost is exposed.
   - Gate 1: Δ(S=2)=1.47 %, Δ(S=3)=1.96 %.
   - Evidence: `docs/gate0.md`, `docs/gate0_trace_decode.json`,
     `docs/gate1.md`.
3. Decision: build the KV-chain fusion first (largest measured family
   share); Q-lora norm+quant kept as a secondary candidate and later left
   unhooked.

## Phase 1 — first stop window (15:00–16:10) and early rounds

- Ran dev probes and KDA rounds `run_dev_001..006`, then formal
  `run_001..004`, all on GPU2/taskset 112-127.
- Triton iterations: 2D tiles, masked 448-prefix store, `tl.split/join`,
  split-block 1024+256, power-of-two chunk stores, cache modifiers,
  persistent `tl.range` — most variants neutral or worse (persistent/slice
  10–90 % slower); tail-slice layout conversions 25–37 % slower.
- 17:09: `run_dev_004` benchmark appeared to hang; the client was killed
  by `timeout 580` ("Terminated", exit 143) while the remote had written
  `benchmark.json` at 17:09. Fix: read the evidence remotely and fetch it;
  recorded as a KDA shortcoming (`docs/kda_experience.md` case 2).
- Native C++ escalation (`csrc/kv_norm_rope_store.cu`) because mcTlass is
  GEMM-only on this SDK: warp-per-row, 16-byte vectors, shuffle reduction,
  RNE bf16, intra-lane GPT-J RoPE, unmasked stores, write-back before
  `loc<0`. Build failures and fixes: `functions=["add"]` symbol mismatch,
  missing cpp declaration, `data_ptr<long long>` ABI error → use
  `data_ptr<int64_t>()`; three failed builds total.
- Guarded dispatch introduced after unguarded shapes regressed: candidate
  only on measured-good shapes, deployed elsewhere, 1 % no-regression band;
  `run_004` (candidate_005) delivered 2.942x/2.924x/3.175x at
  70.57/73.72/82.37 % util, AA ≤0.26 %, decode bit-identical, prefill ≤2
  bf16 ulp.

## Phase 2 — post-window comparisons and probes (16:10–22:45)

- Hardware reflection with profiling (`scripts/profile_kernels.py` →
  `docs/hardware_utilization.md`): decode m=15 grid-limited (15 blocks,
  wave tail), m=1024 small-transfer regime (copy floor 68 % of envelope),
  m=4096 62 % occupancy, m=8192 100 %, m=16384 38 % but within 1.5 % of the
  copy floor; q-lora 240 regs → 25 % occupancy.
- Official mcoplib-0.4.15 comparison: `fused_rms_norm_rope` has a different
  rounding point (fp32 then cast after RoPE vs deployed bf16-before-RoPE),
  always normalizes Q, and has no bf16 paged store — not a drop-in; no GPU
  timing because the work differs. `dsv4_norm_rope.cu` fast Q kernel
  (`kWarp=64`, `kLPH=8`) and the FP8 MLA store reviewed.
- McFlashInfer comparison: clone `warp_size=32`; installed Metax build
  `kWarpSize=64`; the 32-lane XOR pattern is correct for offsets ≤16 but is
  the mask hazard; 16-byte vectorization already at our max.
- A5/C6/D.1: implemented `csrc/kv_norm_rope_store_cvtpk.cu` and
  `scripts/probe_cvt_pk.py`; the packed `cvt_pk_f32tobf16` is RNE
  (0 mismatches on 1,048,576 random + 262,144 tie pairs), bit-identical to
  the native kernel, performance neutral (−0.8…+1.6 %) → not adopted.
- Quant-fusion audit: routed-MoE SiLU+INT8 f=0.66–0.87 %, S=2.2 → bound
  0.36–0.48 % → REJECT standalone; no kernel.
- 22:45: the env-gated e2e patch installed on the old container's
  `/root/metax_sglang/python` (marker once, `py_compile` ok, module import
  ok, hashes matched the pinned sources).

## Phase 3 — Gate 3 window (2026-12-10 23:32 → 2026-12-11 01:35)

Commands (old container, port 49459 at the time; now 49152):

```bash
S=/root/metax_sglang_start_0522.sh
ACTION=start bash $S                 # S0: 23:34, ready 23:51
# GSP x3 (60 prompts, concurrency 15, system 7782+question 410, out 64, seed 0)
ACTION=stop bash $S; ACTION=start bash $S   # A/A: 00:03, ready 00:26
# GSP x7 + prefill random 8192/output 64 seeds 2-5
ACTION=stop bash $S
QK_NORM_ROPE_CANDIDATE=1 QK_CAND_KV_IMPL=auto \
  QK_CAND_ALLOWED_M_KV=4096,8192,16384 QK_CAND_ALLOWED_M_QLORA=none \
  ACTION=start bash $S               # S5: 00:54, ready 01:18
# GSP x4 + prefill seeds 2-5
ACTION=stop bash $S
python3 scripts/e2e_patch.py --revert --source /root/metax_sglang/python
```

Results:

- S0 GSP: r1 345.66/625.71/27.94, r2 459.30/450.06/25.48, r3
  461.78/519.79/22.66 (out tok/s / median TTFT ms / median TPOT ms).
- A/A GSP r1–r7: 395.31/495.44/25.30, 444.39/468.12/25.15,
  469.02/448.02/23.84, 455.87/437.54/23.60, 482.65/459.21/23.64,
  469.75/383.89/23.32, 480.32/378.84/22.56.
- S5 GSP r1–r4: 410.22/403.67/25.43, 464.50/481.93/23.49,
  456.45/446.42/22.44, 436.82/532.86/22.47.
- Prefill baseline seeds 2–5: out 16.42/22.05/18.10/28.94, TTFT
  730.89/662.34/566.20/353.67, E2E 2294.14/1409.88/2046.53/1163.73.
- Prefill S5 seeds 2–5: out 44.84/40.91/41.78/47.18, TTFT
  720.70/614.26/566.12/356.17, E2E 840.02/759.10/885.98/713.38.
- Findings: the GSP first prefill chunk is **8368** tokens, not in the
  guard → the candidate never activated (`/proc/412121/maps` had no
  `qk_kv_cxx.so`); the native path was unreachable because the deployed
  `swa_loc` is int32; the prefill E2E/throughput deltas were baseline
  queueing artifacts (identical token counts, similar TTFT/TPOT).
- Verdict: **Gate 3 NOT DEMONSTRATED (negative)**; `docs/gate3_result.md`,
  `runs/gate3_20261211/`.
- End: service stopped, patch reverted (file byte-identical to backup),
  candidate module/csrc/backup/pyc removed, no GPU process.

## Phase 4 — policy updates, fixes, run_005 prep (2026-12-11 10:30–11:40)

- Policies received: activation plan + coverage table (§12 / file
  §2.1–2.5), PID/zombie hygiene (§5), subreaper supervisor (§5.1a),
  test-evidence contract (§7), host OOM/NUMA (§8), cold/warm (§7.9),
  JIT (§7.10).
- Fixes: native kernel template on int32/int64 `loc`; `_CXX_SHAPES` adds
  8368; sweep adds 2464/3336/6505/7337/8368; `QK_CAND_DEBUG` and
  `QK_CAND_STATS`; 64-bit shuffle mask
  (`__shfl_xor_sync(0xffffffffffffffffull, …)`) after the KernelWiki
  `technique-wave-reduction` page and the official mcoplib mask; SSH port
  default 49152; `scripts/mem_snapshot.sh` wired into `remote_kda.sh`.
- `docs/run_005_prep.md`: exact build/validate/bench commands, 10-file
  hash list, combined source hash `e8529c51…`, prebuild status (CPU-only
  prebuild `PREBUILD_OK` in the old container at 11:24; lost with the
  container).
- `docs/kda_experience.md` updated to 493 lines / 23 concrete cases.

## Phase 5 — container loss, restart, handover (2026-12-11 12:18–17:00)

- ~12:18: the 49459 container lost connectivity (ping/TCP failed); the
  coordinator suspended all sessions; the 49300 0.5.21 service was
  unaffected and was never touched.
- The container was restarted with SSH port **49152**; the rootfs was
  temporary: `/root/metax_sglang`, `/root/kda-tasks`, the start script and
  `/root/.cache/qk_torch_ext` were lost; 0 zombies, 8 GPUs and `/mx-data`
  models present.
- The coordinator redeployed 0.5.22 and the start script; the baseline was
  healthy at 16:15. The mhcplain window (A/A-1 → E → A/A-2) ran and its E
  arm was judged not activated/not applicable (serving `quant_mode=none`).
- Local CPU work: port sweep (operational files → 49152; historical
  evidence docs annotated), memory/NUMA policy, evidence contract,
  activation/coverage updates; run_005 prepared but not run.
- Handover: this document and `docs/handover.md`.

## Failures, fixes and costs

| failure | symptom | fix | cost |
|---|---|---|---|
| `NameError: _ALLOWED_M_KV` | benchmark stage crashed | define per-chain allowlists | full re-run of the chain |
| client timeout vs remote success | `Terminated`/143 while `benchmark.json` existed | fetch remote evidence | ~10 min confusion |
| `--check-benchmark` ≠ acceptance | KDA passed, task gate failed | rework guard-aware acceptance | one dev round |
| stale `candidate.txt` | metadata said `grid=token_head,warps=4` | document in `reason`/dispatch table | audit ambiguity |
| host co-tenancy | `qlora_m1024` 0.975x, AA 0.18 % | formal re-run, 1 % band | ~one round |
| `curl` missing on host | health polls never matched | Python `urllib` / `/dev/tcp` | ~15–20 min |
| stale pidfile / zombies | `kill -0` succeeds on `Z` | script patch; §5 rules | one confused status |
| start script not executable | `Permission denied` | invoke with `bash` | one failed check |
| startup `freeze_gc` self-race | `ConnectionError /freeze_gc` | manual POST after health | one extra step/arm |
| GSP guard miss (m=8368) | candidate inactive, arm invalid | activation fixes + coverage table | the whole Gate 3 window |
| int32 `swa_loc` | native path unreachable | int32/int64 template | part of the same window |
| prefill E2E confound | +51 % E2E not operator | judge TTFT/paired, §7 contract | analysis time |
| 32-bit shuffle mask | passed run_004, violates contract | 64-bit mask, pending revalidation | risk found in review |
| context compaction | state re-verification | STATUS/evidence files | ~10 min |
| host OOM (~03:00) / container loss (12:18) | all remote state lost | coordinator redeploy; local evidence kept | ~4 h remote downtime |
| new-container cache loss | prebuild gone | build recompiles | a few minutes per run |

## Reproducible steps (current container, port 49152)

1. `cd /home/tk/work_new/data/kda-tasks/qk-norm-rope-c550`.
2. `bash scripts/mem_snapshot.sh`; `DEVICE=2 bash scripts/gpu_guard.sh`.
3. `ENV="TASKSET=112-127 DEVICE=2 CANDIDATE_ID=candidate_006
   QK_CAND_KV_IMPL=auto
   QK_CAND_ALLOWED_M_KV=2464,3336,4096,6505,7337,8192,8368,16384
   QK_CAND_ALLOWED_M_QLORA=none"`.
4. `env $ENV bash scripts/remote_kda.sh build run_005`;
   `env $ENV bash scripts/remote_kda.sh validate run_005`;
   `env $ENV bash scripts/remote_kda.sh benchmark run_005`.
5. Gate 3 analysis: `GATE3_DIR=runs/gate3_20261211 python3
   scripts/gate3_analyze.py` (the 2026-12-10 logs).
6. e2e patch: `python3 scripts/e2e_patch.py --apply --source
   /root/metax_sglang/python` (coordinator window only) and `--revert`.
7. Dispatch table: `python3 scripts/dispatch_table.py runs/run_005/benchmark.json`
   (after the formal run).

## What to trust and what not to

- Trust: `runs/run_004/` operator evidence, the Gate 3 logs in
  `runs/gate3_20261211/`, the coverage tables parsed from the service logs,
  the KDA hashes.
- Do not mix: old-container and new-container timing/JIT/cache states;
  cold and warm runs in one A/A band; GSP and prefill metrics; server-log
  throughput and client benchmark throughput.
- Do not reuse: the old pin `d625c3d9…` or the old dispatch table for the
  new container; re-pin after `run_005`.
