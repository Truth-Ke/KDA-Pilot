# KDA Task — fused RMSNorm+INT8 quant prefill (merged cr1-v1 c30e4a83)

Read `task.yaml` and report §12. The tree /home/tk/work_new/metax_sglang is on
merged `release/v0.5.22`; the optimization is env-gated
`MX_ENABLE_FUSE_RMSNORM_QUANT_PREFILL` (default False), wired in
`deepseek_v4.py` (`fuse_attention_input_quant`) and the W8A8 compressed-tensors
scheme (dtype-aware 3-tuple unpack).

Objective: validate the fused RMSNorm+INT8 quant prefill path. Gate 0: exact
semantics vs separate rmsnorm + per_token_quant_int8 (absmax/127, rounding,
bf16 rounding boundary). Gate 1: operator-level A/B on prefill shapes on GPU0,
util_pct + speedup (floor 70%, target 85% or 70%+5%). Gate 2: correctness and
shape sweep; dispatch guard if partial; model QA later. Gate 3 e2e is a later
service window; never start/stop the service.

Rules: GPU0 taskset 240-255 only; before every run check `mx-smi` shows GPU0
with no process and 0% util, otherwise wait. No fabrication.
