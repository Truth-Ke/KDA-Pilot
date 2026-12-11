# C5 — two-batch / single-batch overlap (not viable)

**Mechanism.** TBO/SBO split a batch and pipeline one microbatch's collective
with the other's compute.

**Why not viable.**
- `--enable-two-batch-overlap` is explicitly rejected for DeepSeek-V4.1 by the
  arg hook (`arg_groups/deepseek_v4_hook.py:296`), so it cannot be enabled.
- Single-batch overlap's combine + down-GEMM overlap requires the deep_gemm or
  flashinfer_cutedsl MoE backend (`batch_overlap/single_batch_overlap.py:29-40`);
  this deployment runs the mctlass `MacaGemmMoe` runner, so that path is not the
  one that would engage. The remaining SBO flags are shared-expert dispatch
  scheduling, not the TP post-experts all-reduce.
- Enabling SBO on an untested backend would be a larger change than the Gate
  2/3 budget allows and has no trace evidence to support it.

**Decision: REJECT** as a small env-gated candidate.
