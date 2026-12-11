# KDA Task — indexer score streaming (Gate 0 only, single-instance)

Direction (user, 2026-12-10): DSV4.1 prefill indexer score path. Read
`python/sglang/kernels/ops/attention/dsv4/index_logits.py` and
`python/sglang/srt/layers/attention/dsv4/v41_indexer/scoring.py`; verify the
`int8_mqa_logits` flow (indexer Q × int8 K → [rows, visible_context] logits →
top-k → sparse MLA) and assess:
(a) streaming/on-the-fly top-k to avoid full logits materialization (P4),
(b) per-request actual lengths instead of padding to batch max,
(c) native MACA tile/paged path and top-k fusion.

Deep-dive focus (user): **P2 — passing DeepGEMM non-paged `schedule_meta` to
enable the sparse long-KV route** (windows are 7.1 % of packed KV at 2,539
rows; the default caller uses the conservative dense route). Also assess P4
(streaming/fused top-k; only saves logits write+read: ~18 % of score time at
8K–15K, 14–30 % modeled at 128K) and P5 (`max_seqlen_k` compact output, blocked
on a newer DeepGEMM wheel). Known: the score GEMM is already 39–43 % of the 560
TOPS int8 peak; decode score tuning is closed (1.057×, e2e 0.06 %).

Rules: single-instance only (no PD/CP/DCP/disaggregation/mooncake); GPU5 only
(`CUDA_VISIBLE_DEVICES=5`, `taskset -c 160-175`); check `mx-smi` shows GPU5
free before every run. No code before Gate 0 evidence. Never start/stop the
service. Source `/root/metax_sglang/python`, KDA `/root/kda`.

Deliverable: `docs/gate0.md` — identity, call graph, the DeepGEMM API surface
for the non-paged sparse schedule (signature + semantics), P2/P4/P5 assessment
with evidence and traffic/compute arithmetic, and a Gate 0 verdict per option.
