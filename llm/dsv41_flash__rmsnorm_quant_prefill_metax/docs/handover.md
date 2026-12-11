# Handover — rmsnorm-quant-prefill-c550 → KDA-Pilot

Written 2026-12-11 (handover; last action of the Claude KDA session). This
document is self-contained: current environment, what was concluded, what is
unfinished, exact next commands, evidence hashes, and the hard prohibitions.
It was written CPU-only; no experiment was started and no service was touched.

## 0. Identity

| item | value |
|---|---|
| task | `rmsnorm-quant-prefill-c550` — validate the merged cr1-v1 fused RMSNorm+INT8 quant prefill path (`MX_ENABLE_FUSE_RMSNORM_QUANT_PREFILL`, default off) |
| task dir (authoritative, local) | `/home/tk/work_new/data/kda-tasks/rmsnorm-quant-prefill-c550` |
| remote mirror | `root@10.140.158.130:/root/kda-tasks/rmsnorm-quant-prefill-c550` (port **49152**) |
| Claude session / resume id | `a634ca37-2235-4bdb-ace1-eb14e1dd6e39` |
| transcript | `/home/tk/.claude/projects/-home-tk-work-new-data-kda-tasks-int8-quant-v2-c550/a634ca37-2235-4bdb-ace1-eb14e1dd6e39.jsonl` (the project slug keeps the earlier task name `int8-quant-v2-c550`; the active task is `rmsnorm-quant-prefill-c550`) |
| GPU entitlement | physical **GPU0 only**, `CUDA_VISIBLE_DEVICES=0`, `taskset -c 240-255`, only when the window/coordinator grants it and `mx-smi` shows the GPU free |
| SSH | `ssh -i /home/tk/.ssh/id_rsa_metax -p 49152 root@10.140.158.130` |
| service endpoint | remote `127.0.0.1:30000` (never start/stop/signal it from a KDA session) |

## 1. Current state (snapshot 2026-12-11 16:25-16:35; re-verify before acting)

### 1.1 Container and service

- **New container, SSH port 49152.** The old container (port 49459) was lost
  around 12:18 and restarted; 49459 is deprecated. Port **49300 belongs to an
  unrelated 0.5.21 service and must never be touched**.
- Container rootfs is **ephemeral**: `/root/metax_sglang`, `/root/kda-tasks`
  and the start script were lost in the restart and were redeployed by the
  coordinator. `/mx-data` (models) persists.
- 0.5.22 baseline was restored and healthy at **16:15**. Snapshot:
  launcher PID **5988** (`/opt/conda/bin/python -m sglang.launch_server ...`,
  TP8, DSPARK, `--chunked-prefill-size 16384`, hierarchical cache ratio 1.0),
  pidfile **5986** = `subreaper_exec.py` supervisor (`SGLANG_USE_SUBREAPER`
  default 1), **zombies = 2**, hostname
  `kezengxiang-muxi-dsv41-flash-w4a8-8card5-copy-worker-0`.
- The mhcplain window (A/A-1 → E → A/A-2) was running on all 8 GPUs at that
  moment. Per the coordinator, that session performs `ACTION=stop` and
  `e2e_patch --revert` before this handover. **The writer did not verify the
  post-stop state** (no service control by this session): KDA-Pilot must
  re-check with `ACTION=status`, `pgrep`, `mx-smi`.

### 1.2 Deployment / patch state

- `/root/metax_sglang` redeployed from `release/v0.5.22`; **no `.git`**
  (local mirror HEAD `a5817cbe` = merge of `release/v0.5.22-cr1-v1`, operator
  change `c30e4a83`). `BASE_VERSION=0.5.22`; installed dist metadata is
  `0.5.21+detached.dc2f7dfc49...`, runtime reports
  `0.5.22+detached.dc2f7dfc49.maca3.10.0.8.dsv41`.
- The **cr1-v1 operator is present**: env gate
  `MX_ENABLE_FUSE_RMSNORM_QUANT_PREFILL` at `deepseek_v4.py:964` and
  `deepseek_v4.py:2906`; `layernorm.py` sha256
  `a30a5b051c9ee62682cc40f3c8e6c5d77864b1dc4df9335211a5a93ccfbd2c92`
  (same as before the outage; 2 references to the custom op).
- Rebuilt start script sha256
  `03bb85b3a059597201f65c0ce6f27ff592914c1a6b056a5d3babf4d5ec29229f`;
  it contains **no `numactl`/`membind`** (coordinator added a host-OOM guard
  comment and a memory/NUMA status section).
- Model: `/mx-data/models/DeepSeek-V4.1-Flash-W4A8-PerChannel`, config sha256
  `0c8fb6739599b7f6dbb26216502a56e27f0c3fb54a41e20e30cf3d52fc5782d6`,
  hidden 5120, eps 1e-20, moe_intermediate 2304, 384 experts, top-6,
  `quant_method=compressed-tensors`.
- Versions: sglang_kernel `0.4.9+maca0.0.0.0.torch2.10.0`, torch
  `2.10.0+metax3.10.0.4.dsv41`, triton `3.6.0+metax3.10.0.4.dsv41torch2.10`,
  mcoplib `0.4.15+g28d5782.maca3.9.0.31.torch2.10`, flashinfer
  `0.2.6+metax3.10.0.4.dsv41torch2.10`, MACA `3.10.0.10`.
- **Candidate_001 patch is NOT applied; both fused-norm envs are OFF**
  (baseline). The exact 10-line `layernorm.py` call-site patch, activation
  marker/counter and rollback are specified in `docs/gate3_request.md` §4.1
  and §10. Do not patch the vendor `sgl_kernel` binary or wheel.

### 1.3 Task state

- Gate 0/Gate 1/Gate 2 operator work: **done** (2026-12-10, old container).
  Verdicts: Gate 0 **FAIL exactness** (bounded equivalence); Gate 1 **FAIL**
  under the original 70% util floor, with candidate_001 later **KEPT** for
  Gate 3 after the user relaxed the floor to a non-veto (2026-12-10 23:05).
- Gate 3 (e2e) for candidate_001: **never run** (queued after mhcplain/qknorm;
  windows were used by other sessions). No Gate 3 data exists on either
  container.
- Incident: 49459 container lost at ~12:18 on 2026-12-11; new 49152 container
  restored 16:15. **All runtime data collected on the old container is void
  for acceptance on 49152** (see §2.7).

## 2. Completed work and conclusions

### 2.1 Gate 0 — semantics (docs/gate0.md)

Merged path (`sgl_kernel.rms_norm_dynamic_per_token_quant_custom`, vendor
kernel `vllm::rms_norm_dynamic_per_token_quant_custom_kernel<bf16,int8,4,16,
512,false>`) vs deployed `sgl_kernel.rmsnorm` + Triton `per_token_quant_int8`:

- q differs by **≤1 int8 level on 0.0195-0.153%** of elements (bound 0.5%);
- scale differs by **≤1 fp32 ULP** (max rel 1.059e-7; bound 2e-7);
- bf16 y differs by **≤1 ULP on ≤7.44e-6** of elements (bound 1e-4);
- merged == empty (torch.empty outputs) **bitwise** on all 10 shapes;
- zero rows: scale `FLT_EPSILON=1.192e-7` (fused) vs `1e-10/127=7.87e-13`
  (separate); q=0 both, no numerical effect;
- arithmetic: the vendor op uses reciprocal-multiply with a non-IEEE
  reciprocal; the deployed Triton form matches
  `round_half_away(y*(127/absmax))` exactly; the exact Triton arm has 0
  mismatches against the strict reference.
- **Verdict: FAIL (not exact)** — bounded-equivalence is a model-QA decision,
  which was never run (service stopped).

### 2.2 Gate 1 — operator A/B (docs/gate1.md, runs/run_001)

In-process ABBA vs the deployed pair, CUDA-graph device time per call,
1500 MHz clock class, A/A ≤0.79%, 10 shapes N=5120:

| arm | weighted eager | prefill kernel x | prefill util | note |
|---|---:|---:|---:|---|
| candidate_000 merged-as-wired | 0.966 | 0.918-1.036 | 27.0-36.0% | REJECT: prefill regression |
| candidate_001 empty outputs | **1.369** | **1.294-1.608** | 41.9-51.5% | best legal variant |
| candidate_002 exact Triton | 1.200 | 1.090-1.400 | 36.5-46.9% | exact but slower |

- Root cause of the merged regression: the deployed wrapper zero-fills both
  outputs — at M=16384, 60.672 µs (int8) + 196.352 µs (bf16) = **257 µs of the
  870.9 µs arm**; the fused kernel itself is 613.9 µs vs the 808 µs separate
  pair (1.32x). The values are bit-identical to the empty-output arm, so the
  fill is pure overhead. **Do not enable the env on the merged wrapper.**
- candidate_001 kernel speedups: decode 1.83x; M=176 1.61x; M=2539 1.36x;
  M=16384 1.29x. Under the 2026-12-10 23:05 acceptance update (util floor no
  longer a standalone veto) it is KEPT for Gate 3.
- **Verdict: Gate 1 FAIL** under the then-binding 70% floor; merged rejected
  independently; candidate_001 reclassified KEPT for e2e.

### 2.3 f/S bound (single-instance prefill and decode)

From the production 176-token EXTEND trace: total device step 274.665 ms,
MCCL 241.38 ms, compute-only 33.29 ms; the attention-input norm+quant pair is
0.309 ms → **f = 0.112% of total / 0.93% of compute-only**. At the empty-arm
S=1.363 the prefill e2e saving is ~0.030% total / 0.25% compute-only —
prefill alone cannot meet the 0.5% bar. Decode estimate: pair 10.28→5.61 µs
per layer ×40 layers = 187 µs vs the task-shared 23.09 ms decode step →
**~0.81% expected e2e** (the Gate 3 hypothesis; never measured).

### 2.4 Forwarded audit claims — verified in this path (docs/gate0.md §4)

- (a) packed DeepEP row: the packed tuple is produced only by the **other**
  env `MX_ENABLE_FUSE_RMSNORM_QUANT` (`post_attention_layernorm`,
  `deepseek_v4.py:2921`), not by `_PREFILL`; the standard dispatcher reads
  `.shape[0]` first and fails loudly; the "silently re-quantized as BF16"
  failure mode was not reproduced. The packed arm remains unsafe to enable
  on the EP1 standard dispatcher.
- (b) no forward-mode gate: **confirmed** — `_PREFILL` affects decode too
  (`deepseek_v4.py:2905`), hence decode guards in Gate 1 and the decode-based
  Gate 3 hypothesis.
- (c) bf16 output hardcoded in the 3-tuple branch: **confirmed**; correct for
  this bf16-activation model, a silent-mis-typing risk elsewhere.

### 2.5 Second-round official mcoplib-0.4.15 audit (docs/mcoplib_official_audit.md)

Negative results, all recorded in `candidates.jsonl`:

- plain official `rms_norm_dynamic_per_token_quant_custom` double-rounds
  `bf16(bf16(x*rms)*w)`; q differs ≤2 levels on up to 5.5-5.7% of elements,
  scale max rel 0.0078 — not a drop-in;
- smooth entry `rms_norm_dynamic_per_token_quant` divides by
  `rms=rsqrt(mean+eps)`, i.e. `x*sqrt(mean+eps)*w` — a formula difference,
  not rounding;
- `scale_dynamic_quant` is 1.08-2.2x slower than the deployed
  `per_token_quant_int8` (tie only at M=16384);
- `moe_swiglu_dynamic_quantize`: TORCH_CHECK fails at 384 experts (limit 128);
  the inner=288 fallback is 7.8-16.6x slower; the fast path requires
  `inner%512==0` (1.17x/1.38x only in synthetic inner-512/1536 cases).
- The packed DeepEP/EP1 contract was re-checked in source and trace; the
  `_PREFILL` single-instance path is unaffected.

### 2.6 Deliverables already written

- `docs/hw_utilization.md` — profiled hardware reflection (achieved 668 GB/s
  fused at 5 B/elem, sep 727 GB/s at 7 B/elem, RSS/instruction-bound, not
  DRAM-bound; McFlashInfer comparison section).
- `docs/kda_experience.md` — 549 lines: effective/ineffective practices,
  20 shortcoming cases, Wiki review, mcoplib/McFlashInfer source experience,
  product/process suggestions.
- `docs/gate3_request.md` — candidate_001 request: env, patch, ablation,
  activation plan/coverage table (§13, includes server-measured **m=8368**),
  evidence contract (§16), NUMA/memory safety (§17).

### 2.7 Data validity and JIT/cache regime (policy §7.9/§7.10)

- Gate 0/Gate 1 are **offline in-process operator measurements**: warm
  steady-state (ABBA calibration, CUDA-graph replay), no serving JIT, no
  prefix cache, no serving-time compilation. They say nothing about e2e.
- **Old-container rule (coordinator): all runtime data from the 49459
  container is void for acceptance on 49152.** This includes run_001 Gate 0/1
  numbers, hwprofile traces and the mcoplib audit timings. Source-level
  findings remain valid (same source shas), but any number used for
  acceptance must be reproduced on 49152.
- For any Gate 3: two separate caches — prefix cache (`--flush-cache`/warm
  rounds, §7.9) and **JIT/kernel cache** (`/root/.cache/sglang/triton`,
  per-container, persists across service restarts but is cold in a new
  container, §7.10). `--skip-server-warmup` does not mean JIT is compiled:
  the first request can trigger `Triton kernel '<name>' took X s to compile
  after serving started` (per TP rank, 2-3 s each). Each arm needs a discarded
  warmup round with the **identical measurement workload** (8k + bs1 +
  candidate shapes), no compile lines in measured rounds, and the OFF arms
  must have the same JIT warm/cold state as the candidate arm.

## 3. Unfinished work and exact next steps

### 3.1 Preconditions (before any experiment)

1. Coordinator confirms the window and that the mhcplain service is stopped
   and reverted; KDA-Pilot never starts/stops the service.
2. Read-only state check: `ACTION=status`, pidfile state, zombies,
   `pgrep -af '[s]glang.launch_server'`, `mx-smi` (GPU free), ports.
3. Re-sync local task tree to 49152 if the rootfs changed again:
   `scp`/`tar` `scripts/`, `docs/`, `task.yaml`, `STATUS.md`, `src/`,
   `eval/`, `candidates.jsonl`, `benchmark.csv`.
4. Re-take the freeze manifest on 49152 (read-only):
   `python scripts/gate3_freeze.py --out runs/gate3_<ts>/freeze.json
   --service-pid "$SVC" --patch-file <patch>`; the §16.1 snapshot is stale
   after the container restart.

### 3.2 Re-run Gate 0/Gate 1 on 49152 (GPU0 window; ~1-1.5 h)

Use new run ids; keep `runs/run_001` as the old-container record.

```bash
# GPU0 free check first: mx-smi shows GPU0 idle, 0% util, no process
CUDA_VISIBLE_DEVICES=0 KDA_DEVICE=0 taskset -c 240-255 \
  python -u eval/validate.py  --out runs/run_002/validate.json  --device cuda:0
CUDA_VISIBLE_DEVICES=0 KDA_DEVICE=0 taskset -c 240-255 \
  python -u eval/benchmark.py --out runs/run_002/benchmark.json --device cuda:0
```

Expected: same bounded-equivalence and speedup ordering as run_001; if
numbers move, treat them as new evidence (do not edit run_001).

### 3.3 Gate 3 for candidate_001 (window owner runs the service)

Follow `docs/gate3_request.md` §12/§13/§16/§17 exactly. Summary:

- apply the 10-line `layernorm.py` patch (§4.1) and set
  `MX_ENABLE_FUSE_RMSNORM_QUANT_PREFILL=1`; **only this one switch**;
  `MX_ENABLE_FUSE_RMSNORM_QUANT` stays OFF;
- each arm = fresh `ACTION=stop` → `ACTION=start` (new timestamped log);
- activation pre/post per arm (`scripts/gate3_activation_check.sh`); baseline
  zero hits/env OFF, candidate env ON + `installed` marker + first-hit shape;
  an unactivated arm is invalid — stop and fix the guard, do not use its
  metrics; coverage must include the server-measured **m=8368** GSP chunk;
- OFF-ON-OFF order B0 → C1 → B0b; paired fixed prompts, same seed,
  temperature 0, `/flush_cache` before every round; token-identical or the
  `B0_len1`/`C1_len1` fallback; A/A band `|B0b-B0|/B0`; pass ≥ max(0.5%, band);
- after timing, re-run the post activation check (dispatch proof) and keep
  `activation_<arm>_post.txt` (comparator requires `PASS`);
- `python scripts/gate3_compare.py --dir runs/gate3 --out runs/gate3/summary.json`
  → PASS/FAIL/INCONCLUSIVE (missing evidence is INCONCLUSIVE, never PASS).
- Expected: decode-driven ~0.81% e2e; prefill-only ~0.07%. Below 0.5% ⇒
  record a negative result and switch direction.

### 3.4 Model QA (not run)

Per protocol: ≥100 prompts + GSM8K + logprob comparison against the baseline
arm; reject regardless of speed if QA fails. The bounded q difference
(≤1 level on ≤0.153%) is the risk item; the zero-row scale clamp has no
numerical effect (q=0).

### 3.5 If Gate 3 is negative

Next directions recorded in `docs/results.md` / `docs/gate3_request.md` §11:
hc_pre GEMM epilogue + norm + quant fusion (not measured), or a
mcoplib-style SIMD-16/16-lane-subgroup fused kernel (the only route with a
chance at the 70% util target per `docs/hw_utilization.md`); do not retry the
merged zeros_like wrapper.

### 3.6 Blockers / dependencies

- Window ownership and service start/stop are external (coordinator); KDA
  sessions are read-only clients.
- The 8-card service occupies all GPUs during other sessions' windows; GPU0
  operator revalidation needs a free GPU window.
- Host memory pressure: at the 16:25 snapshot **node0 had 2.0% free**
  (2643/128680 MB), below the §8 10% headroom rule — no extra load should be
  added until the coordinator clears it.
- Container rootfs is ephemeral; expect to re-sync the task tree after any
  restart.

## 4. Key files, evidence paths and hashes

Local task dir is authoritative. sha256 (2026-12-11 ~16:35; handover/process
docs are newer than this table):

| path | sha256 (short) | content |
|---|---|---|
| `docs/gate0.md` | `6b0514b8b80d74ba...` | semantics, bounds, audit verification |
| `docs/gate1.md` | `5c339b11c8ca1814...` | operator table, verdict, acceptance update |
| `docs/results.md` | `478474337de14745...` | results summary + second round pointer |
| `docs/hw_utilization.md` | `3873e4ffe710bc87...` | profiled hw reflection (153 lines) |
| `docs/mcoplib_official_audit.md` | `d2ad3958e7da760f...` | official mcoplib audit (222 lines) |
| `docs/kda_experience.md` | `663d034ab2b8dc6a...` | KDA experience report (549 lines) |
| `docs/gate3_request.md` | `d86edfa26343acad...` | Gate 3 request + §16 evidence + §17 NUMA |
| `docs/plan.md` | `e0a8d8251604a14c...` | pre-run design |
| `docs/draft.md` | `eca0ddeca004a1ba...` | pre-run draft (timestamp caveat) |
| `src/candidate.py` | `73786a9c95b91c04...` | three arms (merged/empty/triton) |
| `src/cases.py` | `a6b75d4b524c6a79...` | 10-shape matrix, roofline/launch floors |
| `eval/baseline.py` | `b36a75f3519c23ef...` | deployed pair |
| `eval/validate.py` | `48a581f478394961...` | bounded-equivalence gates |
| `eval/benchmark.py` | `5e4cf0d04fd45433...` | ABBA + graph replay |
| `scripts/gate3_freeze.py` | `092a3a5f2e5d382f...` | freeze manifest incl memory block |
| `scripts/gate3_e2e.py` | `5d6b412ad4c3586f...` | SSE client, per-request records |
| `scripts/gate3_compare.py` | `5962bac89bcd4db9...` | OFF-ON-OFF comparator |
| `scripts/gate3_activation_check.sh` | `f0f89db8ce2cbb30...` | supervisor-aware activation check |
| `candidates.jsonl` | `77fc9e54d549f599...` | 6 candidate rows incl negatives |
| `benchmark.csv` | `06c4c3b1205ecbf8...` | run_001 per-case table |
| `runs/run_001/benchmark.json` | `5e51b40b03da39a5...` | formal Gate 1 evidence |
| `runs/run_001/validate.json` | `c85524826bce0f7f...` | formal Gate 0 evidence |
| `runs/run_001/manifest.json` | `31a7548338d540c6...` | run manifest, source hashes |
| `runs/run_001/sha256.txt` | `7c78918e2f53413e...` | source hashes of the gates |
| `runs/run_dev_gate0/` | — | probes, sweeps, hwprofile, mcoplib audit |

Full hashes: `sha256sum <file>` in the task dir; the shortened ones above are
the first 16 hex chars. The remote mirror at 49152 matched these files at
16:30 (re-verify after any restart).

## 5. Risks and hard prohibitions (all still binding)

1. **Never start/stop/signal the 0.5.22 service** (nor anything on 49300).
   The window owner/coordinator does `ACTION=stop` before every
   `ACTION=start`; run `ACTION=status` before/after each arm and record the
   zombie count. A pidfile pointing at a `Z` zombie must not be probed with
   `kill -0`/`kill`; never kill zombies (PID1 is `sleep inf`; only a container
   restart clears them, and KDA must not restart the container). A crash is
   handled as status → stop → start by the owner.
2. **Supervisor lifecycle**: pidfile = `subreaper_exec.py` supervisor; the
   service is its child. Activation `/proc/<pid>/environ|maps` must use the
   service child (`pgrep -f '[p]ython -m sglang.launch_server'` or
   `ps --ppid`), never the supervisor. Stop leaks ~19 zombies before reaping;
   start failure ⇒ `SGLANG_USE_SUBREAPER=0` fallback by the owner, recorded.
3. **Policy 12 (activation + coverage)**: every candidate must ship an
   activation plan and a serving-shape coverage table before e2e; the server
   `#new-token` histogram defines the real shapes (a client 8192-token request
   becomes **8368**); pre/post activation checks must PASS on every arm;
   an unactivated arm is invalid (stop and fix, never use its metrics).
4. **§7.9 warm/cold + §7.10 JIT**: identical `CACHE_FLUSH`, warmup count,
   seed, concurrency and rounds within an A/A series; discard the first warm
   round per arm; record cache hit reports; never mix cold and warm into one
   A/A band. For JIT: discard a warmup round with the exact measurement
   workload, ensure no "took ... to compile after serving started" in
   measured rounds, and give OFF/candidate arms the same JIT state
   (`/root/.cache/sglang/triton` is per-container and cold in a new
   container). Record compile counts/files with the results.
5. **§8 NUMA/OOM**: no `numactl --membind=<single node>` for service or bench
   (CPU `taskset` affinity is allowed); before service start record
   `numactl --hardware`, `/sys/fs/cgroup/memory.max`, `free -g`,
   `/proc/pressure/memory`; during runs use `numastat -m` and `numastat -p`
   on **all TP rank children** (launcher alone shows only ~12 GB); stop adding
   load when any node's free memory < ~10%; after a host OOM audit container /
   49300 / zombies / GPU / ports / tree before any recovery and never restart
   the service directly.
6. **Container ephemerality**: the rootfs (including `/root/metax_sglang`,
   `/root/kda-tasks`, start script) can be lost on restart; `/mx-data`
   persists. Keep evidence local; re-sync and re-freeze after any restart.
7. **Ports**: SSH 49152 only; 49459 is dead; 49300 is off-limits. Service
   endpoint is remote `127.0.0.1:30000`.
8. **Scope and evidence**: single-instance only (no PD/CP/DCP; the
   `MX_ENABLE_PREFILL_COMPRESSED_KV_REUSE` task is withdrawn); never patch
   vendor binaries (SGLang-side call-site only); GPU0 / taskset 240-255 with
   an `mx-smi` free check before every run; no fabricated evidence; old
   container data is void for acceptance.

## 6. Suggestions for KDA-Pilot (resume + acceptance)

1. **Resume**: if resuming the Claude Code session, use transcript id
   `a634ca37-2235-4bdb-ace1-eb14e1dd6e39`; otherwise start from this file +
   `STATUS.md` + `docs/gate3_request.md` (in that order). The local task tree
   is authoritative.
2. **First hour**: re-verify the container/service state read-only; re-take
   the freeze manifest; confirm the redeployed tree still has the operator
   (env gate lines and `layernorm.py` sha); confirm the mhcplain service is
   stopped/reverted and the 8 cards idle before requesting a GPU window.
3. **Acceptance order**: reproduce Gate 0/Gate 1 on 49152 first (a cheap
   sanity anchor; old numbers are void), then run Gate 3 with the §16
   evidence contract. Do not accept an arm without post-timing activation
   proof and per-request records.
4. **Decision hygiene**: record warm/cold and JIT state per arm; use the
   OFF-ON-OFF A/A band; require token-identical or output_len=1; report
   `#new-token` shapes including 8368; keep the pass rule
   ≥ max(0.5%, A/A band).
5. **If the window is short**: prioritize the Gate 3 decode path (the ~0.81%
   hypothesis); prefill-only cannot pass (≤0.07%). If only a GPU0 operator
   window is available, re-run run_002 first and leave Gate 3 to the owner.
6. **Do not**: install KDA-Pilot (per the coordinator's instruction), start
   experiments without a window, touch 49300/49459, or edit `runs/run_001`
   (historical record).
