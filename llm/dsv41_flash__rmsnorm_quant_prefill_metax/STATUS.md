# STATUS — rmsnorm-quant-prefill-c550

Updated 2026-12-10 (close). State: **closed — Gate 0 FAIL (not exact),
Gate 1 FAIL (no arm meets the 70% util floor; the merged path as wired
regresses on prefill).** Service never started, stopped or signalled; all runs
on GPU0 (taskset 240-255) with an mx-smi free check before every run.

## Verdict

- **merged (candidate_000, cr1-v1 as wired)**: REJECT. Prefill kernel speedup
  0.918-0.952x at M>=1024 (1.036x at M=176), util 27.0-36.0%. Direct cause:
  the wrapper's two `torch.zeros_like` fills = 257 us of the 871 us arm at
  M=16384 (profiled); the fused kernel itself is 613.9 us vs the 808 us
  separate pair (1.32x). Values are bit-identical to the empty-output arm.
- **empty (candidate_001, same vendor op + torch.empty)**: the fastest legal
  single-instance variant — weighted eager 1.369x, prefill kernel speedup
  1.294-1.608x, decode 1.83x — but util 41.9-51.5%, below the 70% floor.
  REJECT per the binding util rule; recommended only if the floor is waived
  or after a faster kernel (mcoplib-style SIMD-16/16-lane reduction).
- **triton (candidate_002)**: exact vs the strict reference (0 mismatches),
  1.09-1.40x, util 36.5-46.9% — REJECT per floor and slower than the vendor
  op. Kept as the exactness reference and escalation baseline.

## Gate 0 bounds (run_001/validate.json, 10 shapes)

q <=1 level on 0.0195-0.153% of elements; scale <=1 fp32 ULP (1.059e-7);
y <=1 ULP on <=7.44e-6 of elements; zero-row scale clamps to FLT_EPSILON
(q=0 both). merged == empty bitwise. The vendor uses a reciprocal-multiply
with a non-IEEE reciprocal; the deployed Triton form matches
round_half_away(y*(127/absmax)) exactly; the Triton arm is strict-exact.

## f/S bound

EXTEND 176-token step: norm+quant pair 0.309 ms / 274.665 ms device total
(0.112%), / 33.29 ms compute-only (0.93%). e2e saving f*(1-1/S): 0.030% total
at S=1.363; merged S<1 is a net loss. The operator is a launch-saving
optimisation, not a meaningful prefill e2e lever.

## Forwarded audit (verified in this path)

- The packed DeepEP tuple is emitted only by the **non-`_PREFILL`**
  `MX_ENABLE_FUSE_RMSNORM_QUANT` + `packed_quant` post-attention path
  (deepseek_v4.py:2921), default False and unset in this deployment; the
  `_PREFILL` env only feeds `input_layernorm`. The packed tuple is consumed by
  `forward_deepep` (deepseek_v2.py:1518); on the standard path
  `_maybe_quant_moe_input_once` would fail at `hidden_states.shape[0]` rather
  than silently re-quantize. Not a blocker for the env under test; the packed
  arm remains unvalidated outside DeepEP and must not be enabled there.
- No forward-mode gate: confirmed (decode is affected and measured as guards).
- bf16 out_dtype hardcoded in the 3-tuple branch: confirmed; correct for this
  bf16/int8 model, a silent mis-typing risk otherwise.
- Scope: single-instance only; the path is not gated by is_cp_active, PD/DCP
  or mooncake. `MX_ENABLE_PREFILL_COMPRESSED_KV_REUSE` is out of scope.

## Artifacts

- `docs/gate0.md`, `docs/gate1.md`, `docs/results.md`,
  `docs/hw_utilization.md`, `docs/kda_experience.md`, `docs/draft.md`,
  `docs/plan.md`.
- `src/cases.py`, `src/candidate.py`, `eval/{baseline,validate,benchmark}.py`.
- `runs/run_001/{validate.json,benchmark.json,*.log,sha256.txt}` (hashes:
  candidate `73786a9c…`, cases `a6b75d4b…`, baseline `b36a75f3…`,
  validate `48a581f4…`, benchmark `5e4cf0d0…`).
- `runs/run_dev_gate0/` — Gate 0 probes, fused-kernel sweeps, bench1,
  `hwprofile2/` (profiler traces + JSON), production-trace analyses
  (`scripts/analyze_trace.py`, `trace_grids.py`, `trace_detail.py`,
  `step_share.py`).
- `candidates.jsonl` (3 candidates with util/speedup), `benchmark.csv`.

## Process gaps (honest)

- The KDA workspace template again ships no runnable harness (empty `src/`,
  `eval/`, `scripts/`), so the formal evidence was produced with a harness
  adapted from the sibling `int8-quant-v2-c550` task; the `kda.py` stage CLI
  was not used. `docs/draft.md`/`docs/plan.md` were authored at close from the
  pre-run design (no stage timestamps). Recorded in docs/kda_experience.md.

## Stop

Time budget reached at close. No fabricated evidence; every number in the
docs is traceable to a JSON/log in this workspace. No vendor binary was
patched. No service control was issued.

## Second round (2026-12-10, kda-int8v2 official mcoplib audit)

New deliverable `docs/mcoplib_official_audit.md` (source audit + GPU0
measurements, `scripts/mcoplib_audit.py`, evidence
`runs/run_dev_gate0/mcoplib_audit/`, logs `mcoplib_audit{,2}.log`).
McFlashInfer comparison appended to `docs/hw_utilization.md`.

Findings:
- Official `rms_norm_dynamic_per_token_quant` (smooth/after_res/after_norm)
  computes `x / rsqrt(mean+eps) * w` = `x*sqrt(mean)*w`, not the textbook
  `x*rsqrt*w` (its unit test documents it; measured after_norm/y = mean+eps).
  Semantically incompatible; q differs 4.8-4.9% (max 1), scale max_rel >2.
- Official `_custom` (plain) differs from the deployed fused kernel by q
  5.3-5.7% (max 2 levels), scale 0.78% max (double-rounding generic path);
  822.5 us at M=16384 vs 655.6 us deployed fused kernel-only. REJECT.
- Official `scale_dynamic_quant` vs deployed Triton per-token quant:
  q ~0.03-0.04% (max 1), scale <=1 ULP; 1.08-2.2x slower at N=5120/288,
  tie only at M=16384. The "official faster per-token quant" hypothesis is
  REJECTED (negative result).
- Official `moe_swiglu_dynamic_quantize`: 384-expert main MoE fails
  TORCH_CHECK (`supports at most 128 local experts`, moe_swiglu_dq.cu:399).
  At 128 experts with production inner=288 it is 7.8-16.6x slower than
  `silu_and_mul`+quant (expert-centric fallback). Fast token-centric path
  wins only at inner % 512 == 0 (1.17x at 512, 1.38x at 1536, synthetic).
  REJECT for the production layout; the 3.0-3.5% W4A8 fusion ceiling is not
  raisable via this call-site swap.
- Packed DeepEP/EP1 contract: the official padding-output kernel produces the
  packed int8 row + embedded scale correctly, but the consumer contract is
  DeepEP; this deployment (EP1) runs the standard dispatcher (trace shows
  moe_align_block_size + moe_sum_reduce, no DeepEP dispatch kernels). The
  non-_PREFILL packed env remains unsafe here; `_PREFILL` (plain input norm)
  is unaffected.
- Fill/tail (D.2): poison test at N=5120/5124/5128/5136/5200 shows the raw
  fused op writes every element (y/scale no NaN left; q identical to the
  wrapper). The wrapper's zeros_like is a fill-zero safety net, not needed at
  these shapes.
- McFlashInfer: no int8 activation quant kernel to borrow (quantization.cuh is
  bit-packing only; quant.py is scale_and_clamp only). Installed flashinfer
  0.2.6 lacks get_maca_arch; mxcc default device target is xcore1000; C550 is
  xcore1500 naming. Comparison table in docs/hw_utilization.md.

## Acceptance update (user 2026-12-10 23:05-23:15)

- Roofline >=70% is **no longer a standalone veto**; still optimize toward it.
- 90-minute rule: keep a candidate whose e2e gain is >=0.5%, then start the
  next optimization; otherwise record a negative result and switch direction.
- Gate 3 e2e: baseline = deployed `start_0522.sh` as-is with candidate envs
  OFF; candidate = **one** operator/env; multi-switch requires one-by-one
  ablation + A/A noise band; pass at >=0.5% above baseline/noise.
- Candidate_001 (vendor fused op + `torch.empty` outputs, env
  `MX_ENABLE_FUSE_RMSNORM_QUANT_PREFILL=1`, SGLang call-site patch) is now
  **kept for Gate 3**: operator speedup 1.29-1.83x. Request:
  `docs/gate3_request.md` (env, 10-line patch, ablation matrix B0/B0'/A1/C1/N1,
  expected decode e2e ~0.81% at f=1.78%, prefill ~0.07%, rollback, QA).
  Client script `scripts/gate3_e2e.py` (no service control). Baseline is the
  current deployment (both fused-norm envs OFF, verified in the start script).
- The merged-as-wired path (candidate_000) remains REJECTED (zero-fill
  prefill regression); N1 is its diagnostic arm.
- If Gate 3 fails, next direction: hc_pre GEMM epilogue + norm + quant fusion
  (mctlass epilogue; not measured yet).


## E2E lessons recorded (user 2026-12-11, window 2)

1. Shape guards must cover the real GSP chunk **m=8368**, not 8192. Our
   candidate has no shape dispatch, but the operator/QA shape list now
   includes M=8368 and no guard may be written at 8192-only.
2. Token trajectories / speculative acceptance lengths can fake large
   throughput gains. Gate 3 protocol updated: paired same-seed fixed prompt
   set, `/flush_cache` in every arm/round, per-request response hashes, and
   the throughput ratio is trusted only when the candidate is
   **token-identical** to the baseline; otherwise fall back to
   **output_len=1** or mark INCONCLUSIVE. Implemented in
   `scripts/gate3_e2e.py` and `scripts/gate3_compare.py`, documented in
   `docs/gate3_request.md` §12.

## Policy 12 — e2e activation + shape coverage (immediate, 2026-12-11)

Applied to candidate_001 (fused RMSNorm+quant input path):
- Activation plan + serving-shape coverage table: `docs/gate3_request.md` §13
  and `task.yaml` (`deployment_activation`). Baseline has the env OFF and must
  show zero candidate hits; candidate must show the env in
  `/proc/<pid>/environ`, the `[GATE3 candidate_001] installed` marker and a
  first-hit `shape=(M,5120)` line.
- Checker: `scripts/gate3_activation_check.sh --arm {baseline|candidate}
  --stage {pre|post}` (CPU-only; reads /proc, launch log, mx-smi). Any FAIL
  invalidates the arm; stop and fix before using its metrics.
- Coverage: N=5120 shape-agnostic vendor op covers all M; the table enumerates
  decode 4*bs/3*bs, prefill 1/176/2539, **GSP first chunk 8368** (client 8192
  request re-tokenizes to 8368), up to chunked-prefill-size 16384. No
  dispatch allowlist; fallback none; uncovered N%4!=0 is not serving.
- Calibration: server `#new-token` from the launch log and per-request
  `usage.prompt_tokens` from `scripts/gate3_e2e.py`; never the benchmark
  request length.

## KDA experience report updated (2026-12-11, round 2)

`docs/kda_experience.md` updated: 549 lines, round-2 sections 7-11 (KDA usage
experience with commands/costs/evidence, 10 new concrete cases 11-20 incl.
m=8368 activation failure, benchmark-vs-server token drift, prefix-cache and
token-trajectory effects, curl missing, pidfile/PID-reuse risk, cross-session
kills, service-access limits, context compaction; Wiki round-2 review; the
mcoplib-0.4.15 and McFlashInfer source-usage experiences; 10 product/process
suggestions).

## PID/zombie hygiene (policy 12 §5, immediate 2026-12-11)

- Deployment entry `/root/metax_sglang_start_0522.sh` patched (backup
  `.bak-20261211-zombie`): `start` detects a `Z` pidfile via
  `/proc/<pid>/stat` and removes the stale pidfile; `status` prints the zombie
  count. Use the root entry, not the old `/root/metax_sglang/start_0522.sh`.
- Window rules recorded in `docs/gate3_request.md` §14 and `task.yaml`
  (`deployment_activation.pid_hygiene`): status before/after every arm with
  zombie counts; stop before every start; a Z pidfile must not be probed with
  kill -0/kill; never kill zombies (PID 1 = sleep inf, 395 zombies on
  2026-12-11); no container restart by KDA sessions; after a crash:
  status (zombie delta) -> stop -> start.
- `scripts/gate3_activation_check.sh` updated: prints pidfile pid/state and
  zombie count; never uses kill -0/kill; pgrep fallback only when the pidfile
  is not a live non-Z process.

## Gate 3 §13 executability check (2026-12-11, CPU-only)

- Activation checker self-test: 6/6 branches behave as specified (baseline
  pre/post PASS, candidate pre/post PASS, two negative cases FAIL); Z-pidfile
  branch verified against real zombie PID 1451 (NOTE + read-only fallback to
  live PID 491263, no kill); zombies=395.
- Live sources: pidfile 491263 state S; newest timestamped launch log
  `launch.0522-20261211-005421.log` has 183 `#new-token` lines (top 176/64/
  123/100/370) and 0 candidate markers in the current baseline window.
- Found/fixed: `ls -t launch.0522-*.log` can pick `launch.0522-off.log`
  (different format); checker now uses `launch.0522-[0-9]*.log`.
- 8368 row waits for the candidate prefill arm to confirm the GSP chunk.

## Subreaper supervisor lifecycle (policy 12 §5.1a, immediate 2026-12-11)

- Deployment entry defaults to `SGLANG_USE_SUBREAPER=1`: pidfile = supervisor
  PID; the service is its child. Activation `/proc/<pid>/environ|maps` must
  use the service child (`pgrep -f 'python -m sglang.launch_server'` or
  `ps --ppid <pidfile-pid>`), not the supervisor. Stop leaks ~19 zombies
  (one per TP rank); the supervisor reaps orphans (unit test +0; no-supervisor
  control +1).
- If start fails at the supervisor, fall back with
  `SGLANG_USE_SUBREAPER=0 ACTION=start ...` and record it in gate3_result.md.
- `scripts/gate3_activation_check.sh` updated: prints supervisor_pid/state and
  service_pid, verdicts use the service child, and `GATE3_SERVICE_PID` is a
  self-test override (tests never probe the live service). Supervisor-aware
  self-test passes 6/6 branches. Observed zombies rose 395 -> 416 during the
  coordinator's start/stop verification (consistent with the ~19/stop leak).
- Rules recorded in `docs/gate3_request.md` §15 and `task.yaml`.

## Evidence contract implemented (policy 12 §7, 2026-12-11, CPU-only)

- `scripts/gate3_freeze.py`: freeze manifest (host/OS, source identity with
  the no-.git note + mirror HEAD a5817cbe/c30e4a83, start-script +
  layernorm.py + patch sha256, sglang dist 0.5.21 -> runtime 0.5.22 via
  source BASE_VERSION, sglang_kernel/torch/triton/mcoplib/flashinfer/MACA,
  model config sha + fields, server command and env from the service child).
  Read-only dry-run on the serving host PASS: host `kezengxiang-muxi-dsv41-flash-w4a8-8card5-worker-0`; start-script sha cfdc4314...,
  layernorm.py sha a30a5b05..., model sha 0c8fb673...; live service child
  519187 (`--speculative-algorithm DSPARK --chunked-prefill-size 16384
  --tp-size 8 --pp-size 1 --dp-size 1 --ep-size 1 --quantization
  compressed-tensors`), pidfile 519185 = subreaper supervisor (Ss).
- `scripts/gate3_e2e.py`: streaming SSE client; per-request TTFT/TPOT/E2E,
  finish_reason/truncated/error/success, prompt/response sha, real
  `meta_info` spec-acceptance, and the 13-key `normalized` row. Fake-SSE
  self-test (`gate3_e2e_selftest.py`) PASS.
- `scripts/gate3_compare.py`: OFF-ON-OFF (B0/C1/B0b), A/A band from B0 vs
  B0b, pass >= max(0.5%, band), token-identical or len1 fallback, evidence
  completeness, post-timing `activation_*_post.txt` PASS required; missing
  evidence => INCONCLUSIVE. Synthetic self-test (`gate3_compare_selftest.py`)
  PASS: 1.5% -> PASS, 0.3% -> FAIL, missing candidate post proof ->
  INCONCLUSIVE, differing trajectories -> len1 PASS, missing `sla` ->
  INCONCLUSIVE.
- Docs: `docs/gate3_request.md` §16 (freeze, normalized row, per-request,
  OFF-ON-OFF, dispatch proof, model-QA fields, executability) and §12
  updated to the B0/C1/B0b command block; task.yaml gained
  `evidence_contract`. Scripts synced to the serving host under
  `/root/kda-tasks/rmsnorm-quant-prefill-c550/scripts/`.

## Remote container outage — operations paused (2026-12-11 ~12:18, coordinator notice)

- Coordinator reports the 49459 test container lost connectivity around
  12:18 (ping and TCP 49459 fail); port 49300 on the same machine is still
  open and its 0.5.21 service is unaffected — **49300 must not be touched**.
- All remote operations paused per instruction: no ssh retries, no service
  start/stop, no remote tree changes, no container restart. The mhcplain
  window is paused; no bench data was produced.
- Last known good remote state (before the outage): Gate 3 scripts and
  docs synced to /root/kda-tasks/rmsnorm-quant-prefill-c550/ with matching
  sha256 (gate3_request.md 822b1cf3..., gate3_compare.py 5962bac8...,
  gate3_freeze.py 9f9cf071..., gate3_e2e.py 5d6b412a...); freeze dry-run
  output was in remote /tmp only, its values are recorded in
  docs/gate3_request.md §16.
- Local work is intact; no GPU job and no service control was performed.
  Standby until the coordinator confirms 49459 is back.

## New container access and lost rootfs (2026-12-11, coordinator notice)

- Old 49459 container was restarted; the new SSH port is **49152**
  (`root@10.140.158.130 -p 49152`, key `/home/tk/.ssh/id_rsa_metax`
  unchanged). 49459 must not be used anymore; 49300 must never be touched.
- The new rootfs is ephemeral: `/root/metax_sglang`, `/root/kda-tasks` and
  `/root/metax_sglang_start_0522.sh` are gone. 0 zombies, 8 GPUs present,
  `/mx-data` models present. The coordinator is redeploying
  `/root/metax_sglang` from the local `release/v0.5.22` tree, rebuilding the
  start script, then rebuilding the baseline.
- All sessions stay paused until the coordinator sends **go**: no ssh to
  49152 yet, no deployment, no service start/stop. Local task tree is
  authoritative and intact.
- On go: re-sync `scripts/` + docs + `task.yaml` to
  `/root/kda-tasks/rmsnorm-quant-prefill-c550/`, re-take the freeze manifest
  (start-script and `layernorm.py` shas will differ from the pre-outage
  snapshot in §16.1), then read-only verify the rebuilt baseline before any
  window work; first confirm the redeployed tree still contains the
  cr1-v1 operator (`deepseek_v4.py` `fuse_attention_input_quant`, the
  W8A8 compressed-tensors scheme, `sgl_kernel.rms_norm_dynamic_per_token_quant_custom`).

## Memory/NUMA safety (policy 12 §8, immediate 2026-12-11)

- Host OOM ~03:00 caused by single-NUMA-node memory binding of task
  `kezengxiang-muxi-...-worker-0` (node2 exhausted); same risk class as the
  49459 loss. Rules: no `numactl --membind=<single node>` for service or
  bench; taskset CPU affinity allowed, never combined with single-node
  membind; pre-service record `numactl --hardware`, cgroup `memory.max`,
  `free -g`, `/proc/pressure/memory`; during run `numastat -m` and
  `numastat -p <service child>`, stop load below ~10% free on any node;
  after host OOM audit container/49300/zombies/GPU/ports/tree before any
  recovery and never restart the service directly.
- Script audit (local): 0 hits for numactl/membind/cpunodebind/physcpubind
  in both task trees; only `taskset -c 240-255` (GPU0 operator runs). No
  change needed.
- `scripts/gate3_freeze.py` now records a `memory` block (meminfo, cgroup
  memory.max, pressure, numactl --hardware) + service child cgroup; local
  dry-run compiles and populates the block. Runbook: docs/gate3_request.md
  §17; task.yaml `numa_memory_safety`. Remote sync deferred until go.

## 49152 baseline restored — CPU-side checks (2026-12-11 16:20-16:25, read-only)

- New container `kezengxiang-muxi-dsv41-flash-w4a8-8card5-copy-worker-0`;
  0.5.22 baseline healthy, service launcher 5988 (TP8, DSPARK, chunked-prefill
  16384), supervisor pidfile 5986 (`subreaper_exec.py`), zombies=2. mhcplain
  window active on all 8 GPUs; KDA sessions stay CPU-only.
- Redeployed tree still contains the cr1-v1 operator: env gate
  `MX_ENABLE_FUSE_RMSNORM_QUANT_PREFILL` at `deepseek_v4.py:964,2906`;
  `layernorm.py` sha a30a5b05... (same as pre-outage, 2 custom-op hits);
  `BASE_VERSION=0.5.22`, no `.git`. Start script rebuilt: sha 03bb85b3...,
  contains no numactl/membind (coordinator added a host-OOM guard comment and
  a memory/NUMA status section).
- Remote task dir `/root/kda-tasks/rmsnorm-quant-prefill-c550` matches local
  sha256 for scripts/docs/task.yaml/STATUS (restored at 16:15).
- Freeze dry-run with the live service child (read-only): versions unchanged
  (sglang dist 0.5.21 -> runtime 0.5.22+detached..., sglang_kernel 0.4.9,
  torch 2.10.0+metax3.10.0.4, triton 3.6.0, mcoplib 0.4.15, flashinfer
  0.2.6, MACA 3.10.0.10); cgroup memory.max 687194767360 (640 GiB);
  service cgroup `0::/`.
- Memory/NUMA observation (policy 12 §8.3): node0 free 2643/128680 MB (2.0%),
  nodes 2/4/6 ~18 GB (~14%), odd nodes 43-59 GB, MemAvailable 298 GB; 8
  scheduler ranks ~44.2 GB each (~354 GB total), AnonHugePages 48,336 MB on
  each even node. Node0 is already below the 10% headroom rule — no extra
  load should be added in the current window. Runbook §17.3 updated.

## Port migration 49459 -> 49152 (2026-12-11 16:24, coordinator notice)

- Functional references updated after grep of both session task dirs:
  `int8-quant-v2-c550/scripts/remote_kda.sh` now uses
  `REMOTE_PORT=${REMOTE_PORT:-49152}`; `rmsnorm-quant-prefill-c550/task.yaml`
  and `int8-quant-v2-c550/task.yaml` have `host_port: 49152`. No
  `remote_graph.sh` or other remote script exists in this task; the service
  endpoint remains remote `127.0.0.1:30000`.
- Historical mentions of 49459 in STATUS/docs are kept as dated records
  (outage and migration evidence, not executable); numeric substrings inside
  `runs/*.json` benchmark data were not touched. No executable reference to
  49459 remains.

## HANDOVER_DONE (2026-12-11 17:48)

HANDOVER_DONE — task handed to KDA-Pilot. Wrote `docs/handover.md` (state,
conclusions, exact next commands, evidence hashes, risks/prohibitions,
resume/acceptance suggestions) and `docs/process.md` (timeline, decisions,
commands, results, failures/fixes, time, reproducible steps). No experiment
started; no service action by this session (mhcplain owns its stop/revert).
Local tree authoritative; docs and this STATUS synced to the 49152 mirror.
