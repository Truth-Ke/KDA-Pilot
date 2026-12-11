# KDA Task — prefill sparse attention (EXTEND 12.1%) on C550

Read `task.yaml` and report §10.4.5 (EXTEND: sparse_attn_global_fwd 87.8 ms,
12.1% of EXTEND GPU time) and §12.4 gates.

Objective: Gate 0 first — identify the deployed prefill sparse-attention
kernel from source/trace (`flash_mla_sparse_fwd` / sm90 paths / MACA
selection), its config surface (split, tile, topk_length, q8kv8, dense
threshold `SGLANG_DSA_PREFILL_DENSE_ATTN_KV_LEN_THRESHOLD`), and whether any
legal tunable exists on C550. If the entry is a fixed binary with no config
surface, record Gate 0 REJECT with evidence and stop. If a surface exists:
Gate 1 operator A/B on prefill shapes on GPU7 with util_pct (floor 70%, target
85% or 70%+5%), Gate 2 correctness/shape sweep, dispatch guard; mctlass
escalation allowed. Never start/stop the service.

Rules: GPU7 taskset 192-207 only; before every run check `mx-smi` shows GPU7
with no process and 0% util, otherwise wait. No fabrication.
