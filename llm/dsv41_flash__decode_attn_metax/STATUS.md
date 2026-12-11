# STATUS — decode-attn-c550

2026-12-11: SSH endpoint updated to 49152 across scripts/task.yaml/docs in this
task dir (service unchanged at 127.0.0.1:30000); no remote operations performed.

Updated 2026-12-10 22:40 (+08:00). **GPU3 reassignment**: the coordinator's
new sub-task (decode attention McFlashInfer xcore1500 feasibility Gate 0) runs
on **GPU3 / taskset 128-143**, `CUDA_VISIBLE_DEVICES=3`; the earlier GPU5
evidence in this file is historical. Every new run passes the GPU3 idle check
(`mx-smi`: 0 %, no process). The 0.5.22 service has never been started,
stopped or signalled by this task.

## 2026-12-10 22:30 — McFlashInfer xcore1500 source feasibility Gate 0: REJECT for source replacement

Question: can the McFlashInfer xcore1500 MLA sources replace/improve the
deployed sparse-MLA decode (1.922 ms/step = 9.72 %, main 1.491 + combine
0.431)? Full analysis and evidence: `docs/gate0-mcflashinfer.md`.

- **Relationship**: the deployed decode is the prebuilt `flash_mla` 1.0.1
  extension (sha256 `8047a62d…`, Arch1000/1500/1600 fatbins, FlashMLA
  lineage, `sparse_decode_fwd`). McFlashInfer is a separate dense-MLA
  codebase; the installed `flashinfer` 0.2.6+metax ships its headers but is
  not the service's decode path. Local checkout and installed headers are
  different revisions (sha256 mismatch). No source swap exists.
- **Arch (measured)**: device is **xcore1004**. A default-compiled kernel
  reports 1004; an xcore1000 image runs (reports 1000); an **xcore1500 image
  fails to load** (`ErrorNoBinaryForGpu`); a multi-arch image runs the
  xcore1000 image. `__MACA_ARCH__ == 1500` is unreachable; the xcore1500
  multistage kernel is dead code here. smem = 64 KiB/block and /SM, so
  McFlashInfer's dispatcher selects `NUM_STAGES=1` (2-stage needs ≥128 KiB).
- **Sparse coverage**: McFlashInfer MLA is dense paged MLA (page list,
  kv_start/kv_end, causal mask, dense split merge). No per-query topk,
  `attn_sink`, or sparse combine. Sparse is **not covered**.
- **Pattern availability (measured, `runs/mcflashinfer_gate0/`)**:
  LDS_TRANS **unavailable** (compiler requires xcore1500+; error text in
  `trans_*.log`); LDGBSM b128 **available** on 1004/1000 (compiles/runs;
  swizzle/barrier semantics still to validate); swizzle helpers **available**
  (MACA formulas, brief D); multistage **unavailable as shipped** (64 KiB
  smem); split-KV scheduler/merge **design reference only**.
- **Decision**: reject the xcore1500 source path. The existing mcTlass
  union-KV escalation remains the base; `docs/mctlass-proposal.md` now records
  which McFlashInfer patterns are adoptable (swizzle, optional BSM) and which
  are excluded by measured limits (LDS_TRANS, 2-stage). No vendor binary
  patched; no service action.

Updated 2026-12-10 (after the Gate-0 re-open benchmark). **Window OPEN
indefinitely**: the coordinator's 16:10 closing message was cancelled, the
just-started service was killed, and all GPUs are free; GPU5 / taskset
160-175 are ours until further notice. The 0.5.22 service has never been
started, stopped or signalled by this task. Run inventory: `runs/INDEX.md`.

CPU phase, production trace analysis, the GPU stop-window measurement and the
Gate-0 re-open (selectable alternative backend) are complete. **No candidate
is accepted; the task is not closed** — per the binding rule the deployed
attention kernel is below the 70 % utilization floor at serving shapes, and
the only in-tree alternative (Triton int8, candidate_005) is 5–15× slower, so
the work escalates to a new mcTlass/mcTlassX kernel
(`docs/mctlass-proposal.md`).

## Gate ledger

| gate | evidence | status |
|---|---|---|
| Gate 0 identity | `docs/gate0.md` §1: `dsv4` backend → `flash_mla.flash_mla_with_kvcache` (`deepseek_v4_backend.py:4443/4459`) → prebuilt `flash_mla_cuda` sha256 `8047a62d…`; trace kernel `flash_fwd_splitkv_sparse_mla_kernel<…KVcacheFormat0…>` + split-KV combine | **PASS (identity)** |
| Gate 0 config surface | `docs/gate0.md` §2: no kernel_key/attrs; `num_heads_q ∈ {64,128}` hard check (disasm `(h_q-64)&~64==0`); head_dim ∈ {512,576}; trtllm/sm120/sm100/int8 paths unavailable on C550+bf16 | **REJECT for kernel tuning**; only metadata call-site surface survived |
| Gate 0 re-open (alternative backend) | `docs/gate0.md` §5: selectable alternative exists only via int8 KV (`--kv-cache-dtype int8` + `KVLayout.V4` + `SGLANG_DSV4_TRITON_FLASHMLA_KV=1` → `flash_mla_sparse_decode_triton`); benchmarked on the exact int8-V4 layout, 36 shapes | **REJECT** (candidate_005): speedup 0.068–0.413×, util 0.30–0.74 %, 0/36 accepted, no guard possible |
| Gate 1 | `docs/gate1.md`: decode (bs=15) attention core 1.922 ms/step = **9.72 %** of 19.77 ms; main 1.491 + combine 0.431; scheduler 94.4 µs = **0.48 %** e2e. Verify M=4·bs was **not captured** (DECODE trace is pure decode; EXTEND trace has one prefill span only) | scheduler-only target **REJECT** (<1 % even at S=∞); metadata variants measured below |
| Gate 2 | 36-shape sweep (decode bs 1..15, draft M=3·bs, verify M=4·bs): serial-reuse operator speedup 1.0065–1.0253 (median 1.018), 0/36 meet acceptance | **REJECT** (below 1.05 and util floor) |
| Gate 2 (Triton union-KV rewrite) | `runs/triton_proto`: verify M=60 union case, deployed 181.0 µs vs Triton 2198.1/2730.8 µs (0.082×/0.066×), util 0.32 % of the 6.94 µs union roofline; max_abs 6.1e-5 | **REJECT** — escalation trigger met → mcTlass |
| Gate 2 (mcTlass union-KV v1) | `runs/mctlass_union`: b=15/4-token verify case, distinct per-token lists, union U=896; ours max_abs 6.34e-5 vs torch (deployed 8.30e-5); precomputed-metadata operator 105.6 µs at S=4 vs deployed 165.5 µs (1.57×), util 8.97 % of the 9.47 µs union roofline; S=1/2/7/14/28 = 226/140/141/191/278 µs (S=28 NaNs) | **NOT ACCEPTED** (below 70 % floor) → keep optimizing (candidate_007; v1.1 = candidate_008: 98.0 µs at S=4 premeta, 1.69× vs deployed, util 9.66 %) |
| Gate 3 | not runnable by this task (needs an env-gated service restart; coordinator-owned); serial-reuse is bit-exact so no numerics change | not reached |

## Binding-rule accounting (util_pct + operator speedup per round)

| candidate / kernel | regime reference | measured | util_pct | operator speedup | verdict |
|---|---|---:|---:|---:|---|
| C2 serial-reuse (`get_mla_metadata_kernel` removed) | 2.25 µs in-graph launch floor | 24.6 µs/call | **9 %** | **1.0147** (M=60) / 1.0065–1.0253 sweep | reject: <70 % util, <1.05 speedup |
| C2 jit-serial / parallel / windowed / oh0 | 30.3 µs qm roofline | 558–823 µs/call | 3.7–5.4 % | 0.128–0.188 | reject: MACA metadata mismatch |
| deployed main kernel, decode bs=15 | 7.57 µs qm roofline | 37.2 µs/call (trace) | **20 %** | 1.0 (baseline) | below floor → keep optimizing |
| deployed main kernel, verify M=60 (synthetic main-only) | 30.3 µs qm roofline | ~92 µs/call | **33 %** | 1.0 | below floor → keep optimizing |
| C3 validity hint | 30.3 µs qm roofline | 102.82 → 102.66 µs | ~29 % | 1.0016 | reject: no lever |
| candidate_005 Triton int8 sparse decode (alt backend) | per-shape int8 roofline (608 B/token) | 102–2723 µs/call | 0.30–0.74 % (median 0.71 %) | 0.068–0.413 (median 0.164) | reject: 0/36 above floor, no shape wins |
| candidate_006 union-KV Triton prototype (8 heads, shared KV) | union-KV roofline 6.94 µs (M=60 verify) | 2198–2731 µs/call | 0.32 % | 0.066–0.082 | reject: Triton codegen gap ~100× → escalate mcTlass |
| candidate_007 mcTlass union-KV v1 (S=4, precomputed meta) | union-KV roofline 9.47 µs (b=15×4 tokens, U=896) | 105.6 µs/call | **8.97 %** | **1.567** vs deployed | not accepted: below 70 % floor → keep optimizing |
| candidate_008 mcTlass union-KV v1.1 no-fill (S=4, precomputed meta) | union-KV roofline 9.47 µs | 98.0 µs/call (150.5 with host meta) | **9.66 %** | **1.689** (1.10 with host meta) | not accepted: below 70 % floor → keep optimizing |
| C1 head padding 64→8/16 | — | — | — | — | reject Gate 0 (binary h_q ∈ {64,128}) |
| C4 epilogue fusion | — | — | — | — | reject Gate 0/1 (no hook; indexer is companion task) |

## Window evidence (GPU5, taskset 160-175; window open indefinitely)

- `runs/run_dev_schedmeta_20261210/` — random KV-page run: baseline 111.65
  µs/call, serial-reuse 109.99 (1.0147×), JIT variants 5–8× slower.
- `runs/run_dev_schedmeta_contig/` — production-like contiguous KV: baseline
  105.01 µs/call, serial-reuse 103.48 (1.0147×); 36-shape sweep median 1.018×.
- `runs/valid_hint/` — `indices_all_valid_per_q=True`: 1.0016×, bitwise equal.
- `runs/launch_floor/graph.json` — in-graph launch floor 2.25 µs/launch
  (40-launch graph), 1.77 µs (100); Python-launch floor 20 µs not applicable.
- `runs/triton_int8_alt/ab.json` — Gate-0 re-open: deployed int8 flash_mla vs
  in-tree Triton `flash_mla_sparse_decode_triton` on the exact int8-V4 cache
  layout, 36 shapes: alt speedup 0.068–0.413× (median 0.164), alt util
  0.30–0.74 %, deployed util 0.79–10.8 %, outputs max_abs 4.88e-4, 0/36
  accepted. The alternative is selectable only with int8 KV and loses badly.
- `runs/triton_proto/ab.json` — union-KV Triton prototype (8 heads, one KV
  load per request): deployed 181.0 µs vs Triton 2198.1 µs (bm16_bn16,
  0.082×) / 2730.8 µs (bm8_bn16, 0.066×); util 0.32 % of the 6.94 µs union
  roofline; max_abs 6.1e-5. Triton language closed → mcTlass escalation.
- `runs/mctlass_smoke/` — pinned mcFlashMLA rebuilt in place (22/22 objects)
  and executed on C550 with the arch-1004→xcore1000 workspace patch; sparse
  decode b=1, h_q=64, topk=640 vs torch: max_abs 3.95e-5 (d=576) and 4.16e-5
  after the 512-dim port (d=512); 49.5/50.9 µs per call.
- `runs/mctlass_union/` — mcTlass union-KV kernel v1: b=15 requests × 4
  tokens, distinct per-token lists, union U=896; correct (6.34e-5 vs torch)
  and 105.6 µs at S=4 with precomputed metadata vs deployed 165.5 µs
  (1.57×); util 8.97 % of the 9.47 µs union roofline (below the floor).
  Split sweep S=1..28 and the host-metadata cost are in `ours_s*.json` /
  `ours.json`; S=28 returns NaNs (open bug). v1.1 (no per-call fill kernels):
  98.0 µs at S=4 premeta / 150.5 µs full, correctness 6.02e-5
  (`ours_nofill_s4.json`, `ours_nofill_s6.json`).
- `runs/mctlass_union/prof/` — torch-profiler traces of our union kernel
  (S=4/6/7/8) and the deployed operator on the same case. Kernel args: ours
  grid [1,1,60] at S=4 (0.58 blocks/AP), 512 threads, 256 regs/thread
  (saturates the AP register file), 64 KiB smem (1 CTA/AP), 14 % achieved
  occupancy; deployed [1,1,104] at 25 %. Reflection and cited wiki facts:
  `docs/hw-reflection.md`. KDA experience report: `docs/kda_experience.md`.
- Key finding: SGLang's `flashmla_sched_meta` JIT does **not** match the MACA
  FlashMLA 1.0.1 scheduler (num_splits 120/140 vs baseline 140; partition
  entries never bit-equal) and makes the extension 5–8× slower — the
  Blackwell precompute path cannot be enabled on C550 as-is.
- Stage correction: the DECODE trace is pure decode at bs=15 (M=15), not
  target verify (family 47.9 µs/call matches synthetic M=15, not M=60).

## Escalation (armed, in progress)

Roofline/regime analysis and the binding thresholds are in
`docs/results.md` §1.1/§4.1/§5.1; the trigger holds (deployed kernel at
20–33 % util, no legal config). New-kernel target: ≥70 % floor / ≥85 % goal of
the per-request shared roofline (M=60 6.94 µs → ≤9.91 µs at 70 %, ≤8.16 µs at
85 %), full decode/draft/verify sweep, prefill guard, frozen correctness plus
model-level QA equivalence. Design, tiles, build line and integration route:
`docs/mctlass-proposal.md`; local source
`/home/tk/work_new/data/metax/MetaX-MACA/mcFlashMLA` @ `82c9f1b`.

**Platform validated (2026-12-10, GPU5)** — the pinned repo builds on the host
(22/22 objects, `flash_mla_cuda` linked; `scripts/build_mctlass.sh`), the
device arch `xcore1004` is mapped to `Arch::xcore1000` in the workspace copy
(one-line patch, `.orig` kept; the deployed .so carries only
xcore1000/1500/1600 fatbins and runs here), and the smoke test
(`runs/mctlass_smoke/`) matches a torch reference to max_abs 3.95e-5 at
49.5 µs/call (b=1, h_q=64, topk=640, d_qk=576). **Blocker**: the deployed
0.5.22 extension is built from `mxc500-3.10.0.4-dsv41` and supports 512-dim
bf16 sparse decode + `attn_sink`; the pinned public repo is 576-dim only and
has no sink. The union kernel must target the 512 layout — next step is the
dsv41 source from the vendor/coordinator or the `kHeadDimRope = 0` 512 port
(`docs/results.md` §5.2).

## Next steps

0. Failing-shape policy decided: guarded dispatch (option a) was built and
   measured — `docs/dispatch-table.md` + `src/shape_guard.py` — but **0/36
   shapes reach the 70 % floor and 0/36 are admitted**, so the guard set is
   empty; option (b), the mcTlass rewrite, is selected. The guard mechanism is
   frozen and will be reused (with per-shape evidence) for the mcTlass sweep.
0b. Gate-0 re-open closed: the in-tree Triton alternative is selectable only
   with int8 KV and is 5–15× slower at every serving shape (candidate_005
   reject, `docs/gate0.md` §5, `docs/results.md` §4.3). No dispatch can help.
0c. Triton language closed for the rewrite: the union-KV prototype is
   0.066–0.082× the deployed kernel at 0.32 % of the union roofline
   (candidate_006, `docs/results.md` §4.4). The escalation trigger is met;
   next is mcTlass/mcTlassEx milestone 2 (`docs/mctlass-proposal.md`).
0d. mcTlass platform + union-kernel v1 done: build 22/22, arch-1004 mapping,
   512-dim port (4.16e-5 smoke), union kernel correct (6.34e-5) and 1.57× vs
   deployed at S=4 — but util 8.97 % (below the 70 % floor). Next tuning:
   32-row tile (remove the 2× row waste), kBlockN, device-side metadata
   (78 µs/call host cost today), K-load vectorization; fix the S≥28 NaN;
   then the full decode/draft/verify sweep and the model-QA gate.
1. Implement the union-KV reference (milestone 1) and validate it against the
   deployed kernel on real metadata before timing. *Synthetic CPU validation
   passes: `src/union_reference.py` matches naive FP32 attention to 2.98e-7
   (with and without sink); real-metadata check pending a GPU window.*
2. Build the mcTlass sparse-MLA kernel under `src/mctlass_sparse_mla/`;
   validate decode bs=1..15, draft M=3·bs, verify M=4·bs; report util_pct and
   operator speedup per shape.
3. Capture a verify-stage trace (M=4·bs) in a coordinator window with the
   service running — the current evidence covers decode only.
4. Gate 3 e2e (same-script, ≥3 rounds) and model QA equivalence in a
   coordinator-announced service window; default OFF until both pass.

## Blockers / risks

- Verify- and prefill-stage attention shares are unmeasured (EXTEND trace has
  one prefill span); Gate 1 for verify is pending a dedicated capture.
- Synthetic window times are not the trace's layer-averaged absolute times
  (all-extra ratio mix); A/B deltas are valid, absolute utilisation is taken
  from the production trace where available.
- The task is not closed: the 70 % floor is not met by any legal candidate.

## 2026-12-10 23:20 — new acceptance + Gate 3 request (prepared, conditional)

User update 23:05/23:12/23:15: the roofline ≥70% floor is **no longer a
standalone veto**; integration passes when the same-script e2e gain is
**≥0.5% and above the A/A noise band**, with model QA and the full-shape
fallback unchanged. This directly revives the mcTlass union-KV candidate
(9.66% util was the only blocker). Gate 3 request:
`docs/gate3_request.md`.

- Candidate `candidate_008` (union-KV v1.1): S=4 premeta 98.0 µs vs deployed
  165.5 µs (1.689×); host-metadata 150.5 µs (1.10×). Attention core
  1.922 ms/step of 19.77 ms (f=9.72%).
- Expected e2e: premeta **3.08%**, host-metadata **0.69%**; the e2e bar needs
  integrated S ≥ 1.054.
- Envs (default OFF): `SGLANG_DSV4_MCTLASS_UNION=1` and
  `SGLANG_DSV4_MCTLASS_UNION_PREMETA=1`; ablation matrix = baseline, A/A,
  kernel-only, kernel+premeta; rollback = env 0 (deployed path).
- **Not yet submittable**: the env-gated call-site patch, the full 36-shape
  union sweep (fix S=28 NaNs), real-metadata correctness and graph capture
  are prerequisites. No service action by this task.

## 2026-12-11 — policy 12 activation & shape coverage (applied, planned set)

Per `/home/tk/work_new/data/e2e_activation_and_coverage.md` (report policy
12), `task.yaml` now carries `deployment_activation` and
`docs/gate3_request.md` §5 carries the coverage table.

- **Enable**: `SGLANG_DSV4_MCTLASS_UNION=1` (+ optional
  `SGLANG_DSV4_MCTLASS_UNION_PREMETA=1`), default 0; rollback env 0.
- **Activation proof**: union kernel `.so` in `/proc/<pid>/maps`, a per-call
  `CAND_DEBUG` counter, and a marker trace with the union kernel symbol;
  baseline arm env OFF + 0 hits.
- **Measured-shape source**: server-side `#new-token` (GSP warm-8K request
  8192 → **8368** server tokens) and the production DECODE trace / graph
  buckets (bs 1..15, draft 3·bs, verify 4·bs).
- **Coverage (planned)**: verify M=4·bs admitted per shape after the union
  sweep (b=15/M=60 is the measured 1.689× premeta case); decode, draft and
  prefill **m=8368** fall back until measured/admitted. The admitted set is
  **empty** today, so candidate hits must be 0 until the sweep updates it.
- **Per-arm precondition**: baseline 0 candidate hits; candidate >0 only on
  admitted verify shapes and 0 on decode/draft/prefill 8368. An arm with 0
  expected hits is invalid: stop, fix the guard/enable path, do not judge it.
- **Pre-arm commands** (policy 12.3) are embedded in the request; results go
  to `docs/gate3_result.md`.

2026-12-11: `docs/kda_experience.md` updated (625 lines) with the round's KDA
experience, 18 concrete cases (m=8368 activation, benchmark length vs server
tokens, prefix-cache/acceptance confounds, runtime-context failure, teardown
abort, McFlashInfer arch/LDS_TRANS findings, etc.), the MetaX-KernelWiki
review, and the mcoplib-0.4.15 / McFlashInfer source experience plus KDA
product/process suggestions. CPU-only write; no GPU/service action.
2026-12-11: PID/zombie hygiene (policy §5/§5.1a) added to the Gate 3 request's
pre-arm checks: status/start/stop ordering, Z-pidfile handling, no kill of
zombies, no container restart by KDA sessions, zombie counts recorded; the
pidfile now holds the subreaper supervisor, so environ/maps checks use the
service child found by `pgrep -f 'python -m sglang.launch_server'`; fallback
`SGLANG_USE_SUBREAPER=0` recorded if supervisor start fails.
2026-12-11: evidence contract (policy §7) added to the Gate 3 request: freeze
manifest (git SHA/status, start-script sha256, patch/union-.so manifest,
image/library versions, model/client), normalized per-arm rows
(hardware/workload/SLA p50/spec-decode real acceptance/commands/artifacts),
per-request records with failures/truncations, OFF-ON-OFF ordering with A/A
across OFF arms, and a post-timing union-kernel dispatch/trace proof. Pass =
Δ ≥0.5% above the A/A band **and** complete evidence.
2026-12-11: NUMA/OOM hygiene (policy §8) applied — local scripts audited
(`grep -rn "numactl\|membind" --include=*.sh --include=*.py .` → no hits; only
`taskset -c`); Gate 3 request requires pre-start `numactl --hardware`, cgroup
`memory.max`, `free -g`, `/proc/pressure/memory`, runtime `numastat -m`/
`numastat -p <server_pid>`, stop at <10% single-node headroom, and the
host-OOM audit order (container/49300/zombies/GPU/tree before any recovery).

HANDOVER_DONE 2026-12-11: session handover written to `docs/handover.md`
(265 lines) and `docs/process.md` (257 lines); covers all four tasks, current
49152/service state, completed results and conditional Gate 3 paths, key
paths/hashes, policy 12/§7.9/§7.10/§8/zombie risks, and KDA-Pilot resume
suggestions. No new experiments, no service/GPU actions.
