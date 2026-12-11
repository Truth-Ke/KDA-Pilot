# Process log — indexer-score-stream-c550 (2026-12-10 → 2026-12-11)

Chronological record of what was done, in what order, with commands, results,
failures/corrections and approximate durations. Times are local (+08:00) and
approximate where not taken from a file timestamp; every number has an
evidence path in `docs/` or `runs/`.

## 0. Conventions

- All GPU work on GPU5 only (`CUDA_VISIBLE_DEVICES=5`, `taskset -c 160-175`),
  behind `scripts/gpu5_gate.sh` (`mx-smi`: GPU5 no process, 0 % util,
  Available). Service never started/stopped/signalled (coordinator only).
- Host env for GPU runs:
  `MACA_PATH=/opt/maca-3.10.0`,
  `LD_LIBRARY_PATH=/opt/maca-3.10.0/ompi/lib:/opt/maca-3.10.0/lib:/opt/maca-3.10.0/tools/cu-bridge/lib:/opt/maca-3.10.0/mxgpu_llvm/lib`.
- The first GPU import needs `MACA_PATH` (Triton metax driver) and the MACA
  `LD_LIBRARY_PATH` (`libmpi.so.40`); both were discovered by failure (see §4).

## 1. 2026-12-10 — Gate 0 close-out and §12.11 (≈30 min)

- Session resumed from a context summary (the earlier Gate 0 work was done
  before compaction). First action: read report §12.11 properly. A
  `grep -n "12.11"` had matched the task table at line 1519 before the
  section heading at 1917; fixed by `sed -n '1917,2040p'`.
- Integrated §12.11's LiteTopK/DeepSelect numbers into the P4 section of
  `docs/gate0.md` (sampling threshold `(1+α)j`, slab ≤12288, slab top-k,
  default off/SM100 fp4; MACA int8 cannot fuse inside DeepGEMM; portable
  three-kernel form; DeepSelect not portable). Synced docs to the host.

## 2. 2026-12-10 evening — Gate 1 P2 (≈3 h incl. 2 doc passes)

Order of work (each step's evidence path in parentheses):

1. **Read the call site** in the deployed and merged trees
   (`/root/metax_sglang/python/.../index_logits.py` vs
   `/home/tk/work_new/metax_sglang/...`); found the deployed version passes
   `max_seqlen_k` through `_max_seqlen_k_kwargs` while the merged version
   does not. Probed the installed wheel: Python signature has no
   `max_seqlen_k`, and the pybind entry rejects the kwarg (`p2_probe_sig.py`).
2. **Probed the output column space.** First attempt used a torch reference
   of the epilogue math; it matched no cell (the kernel uses a TF32 quad
   reduce), and two calls in one process reused the same allocator block
   (`0x7f2ffd40b000` twice), so written cells were ambiguous. Fixed with a
   self-identifying injection (`q=1`, `kv[c,0]=c+1`, `weights=1`; recovered
   scored column = value/32−1) and a sentinel probe (pre-fill four same-size
   cached blocks with `-777`, free, call). Result: the entry writes whole
   128-column KV tiles at **global** flat-KV columns
   (`runs/gate1_p2/p2_probe_sentinel.log`).
3. **Differential on the deployed functions**: `flat_index_logits_tiles` +
   `topk_transform_ragged_v2` exactly as `_publish_prefill_blocks` does,
   against a torch window reference. Production selects the global-read set
   on 4/4 rows, the true-window set on 0/4; `row_starts=starts` fixes it to
   4/4 (`p2_coherence.log`, `p2_consumer_fix.log`). A stride bug (clone
   flattened stride 768→123 and tripped `score_stride % 4`) was fixed with
   `torch.empty_strided(shape, stride)`.
4. **Implemented the P2 call-site patch** `src/index_logits_p2.py`
   (deployed function copy + `get_mqa_logits_metadata` per int8 MACA tile;
   flag-off arm byte-identical).
5. **Reconstructed the production geometry** from the report: 14 requests ×
   8,384 (ratio 2) / 16,768 (ratio 1) compressed = seq_kv 117,376 / 234,752
   → align256 117,504 = the report's [2540, 117,504] = 1.11 GiB; 2,539 rows;
   windows 7.14 %. An earlier "one long request" hypothesis (from the
   report's 3+5 tile call counts) contradicted the allocation and was
   discarded (≈20–30 min lost).
6. **A/B** (`scripts/p2_ab_prod.py`): DeepGEMM default vs
   `schedule_meta`, production and 15,360-row geometries, ratios 2/1.
   Result: sparse route 0.56–0.68× the default kernel, metadata build
   0.22–0.25 ms steady (first call 512.6 ms — Triton compile; warm-up
   dropped). Logits: exact cells 0.036 %, max abs 0.13–0.14 (TF32 quad
   reduce), top-64 sets equal 95.2–95.6 %. First filing had util/TFLOPS 3×
   low (divided by the sum of 3 reps); caught against the report's 39–43 %
   band and re-run.
7. **Docs**: `docs/gate1.md` (A/B, negative, column convention, P4
   counter-evidence from `topk_decode.cu`), `docs/hardware_utilization.md`
   (McFlashInfer table + decode Gate 0 assessment), `docs/gate3_request.md`,
   STATUS/INDEX. All synced.

## 3. 2026-12-10 23:32 → 2026-12-11 12:00 — windows and policy updates
(CPU-only for this session)

- 23:32 first Gate 3 window (kda-qknorm) announced; standby.
- Second Gate 3 window (idxmask) + coordinator e2e lessons: shape guard must
  cover GSP's real chunk **m=8368** (not 8192), and token-trajectory /
  speculative-acceptance differences can fabricate throughput gains (paired
  same-seed; `output_len=1` or token-identical). Recorded in
  `docs/gate3_request.md`.
- S2 re-test window (idxmask, `A/A-1 → S2 → A/A-2`, warm 8K GSP); standby.
- 12-11 10:30 **policy 12** (activation plan + measured-shape coverage,
  per-arm zero/positive hit proof; unactivated arm invalid): recorded in
  `task.yaml` (`deployment_activation`), STATUS, `docs/gate3_request.md`.
- 10:40 KDA experience report requested and written (`docs/kda_experience.md`,
  391 lines); the zombie case was later extended with policy §5.
- 11:30 **subreaper supervisor** (pidfile = supervisor; service child via
  `pgrep -f 'python -m sglang.launch_server'`; ~19 zombies leaked per stop
  without it): recorded in task.yaml/STATUS/gate3_request.
- **§7 evidence contract** (frozen object, normalized result row, metric
  definitions, post-timing execution proof, OFF-ON-OFF/≥3 rounds, per-request
  records): recorded in task.yaml (`e2e_evidence_contract`), STATUS,
  `docs/gate3_request.md`.
- **§8 NUMA/OOM** (no single-node `membind`; pre-start records; runtime
  `numastat` with <10 % headroom stop; post-OOM audit): recorded in
  task.yaml (`host_memory_safety`), STATUS, gate3_request; audited our
  scripts — no `numactl`/`membind`, only `taskset` CPU affinity.

## 4. Failures, corrections, costs

| failure | symptom | fix | cost |
|---|---|---|---|
| guessed epilogue reference | `locate()` returned nulls; ambiguous column space | self-identifying injection + sentinel probe | ≈10 min |
| allocator reuse across calls | same data_ptr for consecutive calls; stale "written" cells | sentinel fill + one call per process | one probe |
| `clone()` on logits | stride 768→123; `score_stride must be a multiple of 4` | `torch.empty_strided(shape, stride)` | one run |
| geometry from profiler call count | "long request" hypothesis contradicted 1.11 GiB | anchor on allocation + `#new-token` + window % | ≈20–30 min |
| derived-metric bug | util/TFLOPS 3× low (sum over reps) | per-call denominator; cross-check report band | re-run ≈2 min |
| `grep "12.11"` | printed the wrong report section | `grep` the heading / `sed` the known range | one read |
| missing `MACA_PATH` / `libmpi.so.40` | Triton driver `TypeError`; torch import OSError | set `MACA_PATH=/opt/maca-3.10.0` + MACA `LD_LIBRARY_PATH` | one failed import each |
| JIT in measured operator | first metadata build 512.6 ms vs 0.22–0.25 ms steady | warm-up reps dropped, cold reported | handled |
| zombie PID (old container) | `/proc/126562` exists but State Z; env/cmdline empty | infer env from `start_0522.sh` + launch log; later policy §5 | one investigation |

## 5. 2026-12-11 12:18 — container loss and recovery

- ≈12:18: 49459 unreachable (ping/TCP); 49300/0.5.21 unaffected (untouched).
  All sessions paused; no ssh retry loops.
- New container on **49152**; rootfs temporary —
  `/root/metax_sglang`, `/root/kda-tasks`, `start_0522.sh` lost; 0 zombies,
  8 GPUs, `/mx-data` models present. Old-container data declared void for
  e2e/cross-container use.
- 16:15: coordinator restored the 0.5.22 baseline (healthy); mhcplain window
  active (`A/A-1 → E → A/A-2`, all 8 GPUs). This session stayed CPU-only.
- Recovery actions: `task.yaml` host_port → 49152; workspace (308 KB) re-synced
  to `/root/kda-tasks/indexer-score-stream-c550`; `/root/metax_sglang/python`
  verified; 49459 audit (0 hits in scripts/src; only historical notes kept).

## 6. 2026-12-11 — P4 and indexer_k Gate 0s (CPU-only, no GPU)

- **P4** (after P2 acceptance): wrote `docs/gate0_p4.md` — logits write+read
  = 12.0–18.7 % of the score call (2×window bytes / 1,558 GB/s vs the
  measured score time), e2e ceiling ~1.0 % at 15,360 tokens and 0.3–0.8 %
  at 2,539; authored `src/p4_stream_score_topk.py` (DeepGEMM+topk baseline vs
  Triton score-only vs Triton score+histogram with `tl.histogram`); checked
  the installed Triton has `tl.histogram(input, num_bins, mask)` by file
  read. Harness compile-checked, **never run**; P4 recorded negative on the
  bound and accepted.
- **indexer_k** (new direction): parsed the existing production trace
  (`scripts/gate0_indexer_k_trace.py` → `docs/indexer_k_trace.json`). The
  named V3.2 pair is not in the deployed model (no dsv4 call site, absent
  from the trace); the deployed V4.1 kernel
  `fused_norm_rope_indexer<bf16,int8,CompressExtend,pagebits6,kUsePDL=false,0,hadamard=false>`
  already fuses RMSNorm+RoPE+int8 quant+store and is 12.2–23.8 µs/step
  (0.005–0.086 % of kernel time). Fast negative; `docs/gate0_indexer_k.md`.

## 7. Reproducibility (exact steps)

1. Sync: `scp -r -i ~/.ssh/id_rsa_metax -P 49152 indexer-score-stream-c550
   root@10.140.158.130:/root/kda-tasks/`.
2. Gate: `bash scripts/gpu5_gate.sh env CUDA_VISIBLE_DEVICES=5
   MACA_PATH=/opt/maca-3.10.0 LD_LIBRARY_PATH=... taskset -c 160-175
   /opt/conda/bin/python <script>`.
3. P2 A/B: `scripts/p2_ab_prod.py` (writes `runs/gate1_p2/ab.json`), probes
   `p2_probe_sentinel.py`, `p2_coherence.py`, `p2_consumer_fix.py`,
   `p2_probe_sig.py`.
4. Trace shares: `python3 scripts/gate0_indexer_k_trace.py` (CPU-only; reads
   the sibling task's trace and writes `docs/indexer_k_trace.json`).
5. P4 (never run): `src/p4_stream_score_topk.py --ratio 2 --rows 2539
   --check` under the same env/gate.

## 8. Time accounting (approximate wall clock)

- Gate 1 P2: ~3 h including probes, one harness-accounting re-run and docs.
- Gate 0 P4 + harness authoring: ~1 h (CPU-only).
- indexer_k Gate 0: ~30 min (CPU-only).
- Policy/recording/standby during windows: ~1 h spread over 12-10 23:32 →
  12-11 12:00.
- Container recovery + workspace re-sync + audit: ~30 min.
- Handover docs: ~30 min.
