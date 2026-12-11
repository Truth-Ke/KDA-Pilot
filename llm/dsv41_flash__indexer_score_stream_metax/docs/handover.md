# Handover — indexer-score-stream-c550 → KDA-Pilot

Written 2026-12-11 as the final action of the Claude session (no new
experiments after this document). This document is the authoritative
handover; the detailed narrative is in `docs/process.md`; current state also
in `STATUS.md`.

## 1. Task / session / GPU

- **Task**: `indexer-score-stream-c550` — DSV4.1 prefill int8 indexer score
  path (Gate 0 flow/API, Gate 1 P2, then two CPU-side Gate 0s: P4 fusion,
  indexer_k chain). Single-instance only; no PD/CP/DCP.
- **KDA session**: Claude Code session id **1970c356-810f-422e-ac67-49a1f1f49338**
  (project dir `-home-tk-work-new-data-kda-tasks-decode-attn-c550`; the
  session started in decode-attn-c550 and was reassigned). Transcript:
  `/home/tk/.claude/projects/-home-tk-work-new-data-kda-tasks-decode-attn-c550/1970c356-810f-422e-ac67-49a1f1f49338.jsonl`.
  Claude is being uninstalled; treat the transcript as read-only history.
- **Workspace (authoritative)**: `/home/tk/work_new/data/kda-tasks/
  indexer-score-stream-c550` (local; synced to the host at
  `/root/kda-tasks/indexer-score-stream-c550`).
- **GPU**: GPU5 only (`CUDA_VISIBLE_DEVICES=5`, `taskset -c 160-175`),
  `mx-smi` free check before every run via `scripts/gpu5_gate.sh`. No GPU
  work is running now.
- **Host**: `root@10.140.158.130`, **SSH port 49152** (old 49459 deprecated
  2026-12-11), key `/home/tk/.ssh/id_rsa_metax`. Service is remote
  `127.0.0.1:30000`; **never start/stop/signal it** (coordinator only);
  **never touch 49300 / the 0.5.21 service**.

## 2. Current status

- **Container**: new container on port 49152 (old 49459 lost ~12:18 on
  2026-12-11; new rootfs was temporary — `/root/metax_sglang`,
  `/root/kda-tasks`, `start_0522.sh` were lost and rebuilt by the
  coordinator). 0.5.22 baseline re-deployed and **healthy since 16:15**;
  0 zombies at handover start, 8 GPUs present, `/mx-data` models present.
- **Current window**: **mhcplain** owns it (`A/A-1 → E → A/A-2`), the
  service occupies all 8 GPUs. No GPU work from this task; do not start
  anything until the coordinator's window logic allows it.
- **Deployment/patch status**: **none of this task's patches is applied**.
  The P2 change exists only as a workspace file `src/index_logits_p2.py`
  (a copy of the deployed `flat_index_logits_tiles` plus `schedule_meta`);
  the deployed tree `/root/metax_sglang/python` is unmodified, no candidate
  env is set. The `row_starts` consumer fix was NOT applied (finding only).
- **Workspace on the host**: `/root/kda-tasks/indexer-score-stream-c550`
  re-synced on 2026-12-11 (308 KB, docs/scripts/src/runs, including
  `runs/gate1_p2/*`). `/root/metax_sglang/python/sglang` confirmed present.
  The old merged-tree copy under `prefill-compressed-kv-reuse-c550/src/
  merged/python` is gone; the harnesses import from `/root/metax_sglang/
  python` and do not need it.
- **Old-container data**: all operator measurements (P2 A/B, sentinel/
  coherence probes) were produced on the **old container** before the 12:18
  loss. Per the coordinator, old-container data is **void for e2e/cross-
  container comparison**; keep it as historical operator evidence only and
  re-validate on 49152 before any reuse. The JSON/log files themselves are
  preserved and re-synced.

## 3. Completed work and conclusions

| item | result | evidence |
|---|---|---|
| Gate 0 — int8 score flow | verified: `flat_index_logits_tiles` → `int8_mqa_logits` → top-k → sparse MLA; P2 APIs exist and are not passed; P4 legal/secondary; P5 blocked (`max_seqlen_k` absent) | `docs/gate0.md` |
| Gate 1 — P2 `schedule_meta` | **operator NEGATIVE**: sparse route 0.56–0.68× the deployed default at the production geometry; +0.22–0.25 ms/tile metadata build; logits agree within TF32 noise (max abs 0.13–0.14; top-64 sets equal 95.2–95.6 %); accepted by the coordinator; no Gate 3 | `docs/gate1.md`, `runs/gate1_p2/ab.json`, `ab.log` |
| Correctness finding — global vs request-relative columns | installed wheel writes **global flat-KV columns** and lacks `max_seqlen_k`; deployed consumer reads **request-relative** columns; deployed-function differential matches the global read 4/4 vs true window 0/4; `row_starts=starts` matches 4/4. **Not applied**; needs model QA | `docs/note_row_starts_column_convention.md`, `runs/gate1_p2/p2_coherence.log`, `p2_consumer_fix.log` |
| P4 — score+top-k streaming fusion | Gate 0 plan + upper bound: logits write+read = 12.0–18.7 % of the score call; e2e ceiling ~1.0 % at 15,360 tokens, 0.3–0.8 % at 2,539. Coordinator accepted the negative; **harness authored, never run** | `docs/gate0_p4.md`, `src/p4_stream_score_topk.py` |
| indexer_k chain | **fast negative**: the named V3.2 pair is not deployed (no dsv4 call site, absent from the trace); the V4.1 kernel `fused_norm_rope_indexer` already fuses RMSNorm+RoPE+int8 quant+store, `kUsePDL=false`, 0.005–0.086 % of step kernel time (max 0.086 %), so even a free rewrite is <0.5 % e2e | `docs/gate0_indexer_k.md`, `docs/indexer_k_trace.json` |
| KDA experience report | 391 lines: usage, 12 shortcomings, wiki review, mcoplib/McFlashInfer experience, suggestions | `docs/kda_experience.md` |
| McFlashInfer assessment | feature comparison + decode Gate 0 assessment (dense-vs-sparse mismatch; C550 64 KiB → 1 stage) | `docs/hardware_utilization.md` |

No candidate was promoted; this task produced **no e2e result** of its own.
JIT cold/warm: the P2 metadata builder's first call took **512.6 ms**
(Triton compile/specialization) versus **0.22–0.25 ms** steady; all A/B
numbers used warm-up-excluded steady state. Any re-run must report cold and
warm separately (policy §7.9/§7.10).

## 4. Unfinished / next steps (exact commands)

1. **Re-validate P2 on 49152 (optional, if ever revisited)** — the old
   numbers are historical. After a window frees GPU5:
   ```bash
   cd /root/kda-tasks/indexer-score-stream-c550
   bash scripts/gpu5_gate.sh env CUDA_VISIBLE_DEVICES=5 \
     MACA_PATH=/opt/maca-3.10.0 \
     LD_LIBRARY_PATH=/opt/maca-3.10.0/ompi/lib:/opt/maca-3.10.0/lib:/opt/maca-3.10.0/tools/cu-bridge/lib:/opt/maca-3.10.0/mxgpu_llvm/lib \
     taskset -c 160-175 /opt/conda/bin/python scripts/p2_ab_prod.py
   ```
   Expect the same 0.56–0.68×; if reproduced, keep P2 closed.
2. **P4 microbenchmark (optional; P4 is closed by the coordinator)** —
   `src/p4_stream_score_topk.py` was authored and compile-checked but never
   run; first run will need Triton/macа debugging. Same env block, add
   `--ratio 2 --rows 2539 --check`. Do not treat it as a candidate.
3. **`row_starts` correctness item** — the only actionable finding. To move
   it: prepare a Gate 3 request per `docs/gate3_request.md` (activation +
   coverage, §7 evidence), apply the consumer change (`row_starts=starts`
   in `topk_transform_ragged_v2`; read `[start,start+lc)` in the torch
   consume path), and run model QA (≥100 prompts + GSM8K + logprob) on a
   coordinator window. It is **not** a perf candidate.
4. **New directions** — none queued. The score GEMM and the mask/top-k chain
   are the only indexer items with ≥0.5 % shares (the latter owned by other
   tasks); P2/P4/indexer_k are closed negative.

Dependencies: `/root/metax_sglang/python` (re-deployed by the coordinator),
`/opt/conda` DeepGEMM 0.6.0 wheel, GPU5 free, coordinator window for any
service-level work.

## 5. Key files and evidence (sha256 first 16 hex; full local paths under
`/home/tk/work_new/data/kda-tasks/indexer-score-stream-c550/`)

| file | sha256[:16] | role |
|---|---|---|
| `task.yaml` | `10045b43aa327fd3` | task contract, activation, evidence, PID/NUMA policies |
| `STATUS.md` | `d005ce54283831ed` | current state + policies + handover line |
| `docs/gate0.md` | `8ecd5cc1c4fd0858` | Gate 0 flow/API/P2-P4-P5 |
| `docs/gate1.md` | `4eba003144586a2f` | P2 A/B, negative, column convention |
| `docs/gate0_p4.md` | `dac6aad18d902e6a` | P4 plan + e2e upper bound |
| `docs/gate0_indexer_k.md` | `7c7bee8918649e5c` | indexer_k fast negative |
| `docs/hardware_utilization.md` | `ec025e21a7b48776` | McFlashInfer comparison + decode Gate 0 |
| `docs/gate3_request.md` | `82c33551c8c4fcee` | protocol/template (policy 12, §7, §8, PID) |
| `docs/note_row_starts_column_convention.md` | `9c32dfe2c5a738e1` | correctness note for the coordinator |
| `docs/kda_experience.md` | `232430e58d36d4d0` | KDA experience report (391 lines) |
| `docs/indexer_k_trace.json` | `ffb5f4f29fea0c69` | per-step trace shares (CPU parse) |
| `runs/gate1_p2/ab.json` | `5b29dc03a8d103fa` | P2 A/B raw results |
| `src/index_logits_p2.py` | `2542c0053e581637` | P2 call-site patch (not applied) |
| `src/p4_stream_score_topk.py` | `ba3708eaf7b5b661` | P4 harness (never run) |
| `scripts/gpu5_gate.sh` | `f9ee6514d59db175` | strict GPU5 guard |

Hashes were computed on the local copies at handover time; after any edit or
sync, re-hash before trusting this table.

## 6. Risks and prohibitions (binding)

- **Policy 12 (activation/coverage)**: every candidate needs an activation
  plan + measured-serving-shape coverage table; baseline arm zero hits,
  candidate arm positive hits on the expected shape (e.g. 8368), otherwise
  the arm is invalid — stop and fix.
- **§7.9 cold/warm**: never mix cold and warm runs; state which is reported.
- **§7.10 JIT**: first-call JIT/compile costs (the 512.6 ms metadata builder
  is an example) must be excluded from steady-state numbers and reported.
- **§8 NUMA/OOM**: no `numactl --membind` to a single node (service or
  bench); record `numactl --hardware`, cgroup `memory.max`, `free -g`,
  `/proc/pressure/memory` before a service; monitor `numastat -m` and
  `numastat -p <server_pid>`, stop at <10 % single-node headroom; after a
  host OOM audit container/0.5.21 (read-only)/zombies/GPU/tree before any
  restart.
- **Zombies/subreaper**: pidfile = supervisor PID (`SGLANG_USE_SUBREAPER=1`);
  activation `/proc` checks must use the service child from
  `pgrep -f 'python -m sglang.launch_server'`; `ACTION=stop` before every
  `ACTION=start`; never `kill -0`/kill a `Z` pidfile; never kill zombies;
  never restart the container; fallback `SGLANG_USE_SUBREAPER=0` and record.
- **Container ephemerality**: the new rootfs is temporary; the local
  workspace is authoritative. After any restart, re-sync
  `/root/kda-tasks/indexer-score-stream-c550` and re-verify
  `/root/metax_sglang/python`.
- **Service**: only the coordinator starts/stops; never signal 30000; never
  touch 49300; single-instance; GPU5 only; no PD/CP/DCP; no new experiments
  in this handover; do not install KDA-Pilot (per the coordinator).

## 7. Resume / acceptance suggestions for KDA-Pilot

1. Read `STATUS.md`, this file, then `docs/process.md`; verify the container
   (49152), the workspace sync, and the hashes in §5.
2. Treat every old-container operator number as historical; if a decision
   depends on it, re-run on 49152 outside a window.
3. Priorities if work continues: (a) the `row_starts` correctness item with
   model QA (the only actionable finding); (b) only then consider new
   operator directions — the indexer score/top-k space is largely explored
   (P2 negative, P4 closed by bound, indexer_k negative, decode attention
   closed earlier).
4. Acceptance remains: e2e ≥0.5 % above the A/A paired band, with policy 12
   activation/coverage and the §7 evidence contract; operator utility is
   informative but not a veto.
5. Do not re-pick P2/P4/indexer_k without new evidence: they are recorded
   negatives in `docs/gate1.md`, `docs/gate0_p4.md`, `docs/gate0_indexer_k.md`.
