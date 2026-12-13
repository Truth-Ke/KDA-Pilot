# KDA-Pilot task: MoE down-GEMM weighted-sum epilogue (GAP-MOE-01)

CPU-only Gate 0 first. No GPU, no service start/stop, until the coordinator
assigns a single-GPU operator slot.

Read first, in this order:
1. `/home/tk/work_new/data/KDA-Pilot-worktrees/dsv41_flash__nv_metax_gap_audit_metax-20261213-232322-3082255/llm/dsv41_flash__nv_metax_gap_audit_metax/docs/dossier_moe_down_gemm_sum_epilogue.md`
2. same task's `docs/gap_matrix.md` (row GAP-MOE-01) and `docs/handoff.md`.
3. `/home/tk/work_new/data/nv_sglang/python/sglang/kernels/ops/moe/fused_moe_triton_kernels.py:372,715-728,1127,1263-1345`
4. deployed `MX: python/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe.py:697-706,1217`;
   `kernels/ops/moe/fused_moe_triton_kernels.py:857-866,1022-1080`;
   mcoplib `op/sglang/csrc/moe/moe_sum_reduce.cu:72`.
5. `llm/docs/metax_kernel_optimization_rules.md` and the MetaX-KernelWiki
   mctlass pages.

Immediate work (CPU): inspect the installed mctlassEx Python surface and
`/opt/maca-3.10.0/include/mctlass/` (or the container's actual path) for an
epilogue/output-mode hook that can add the weighted top-k sum (remove
moe_sum_reduce); confirm the exact reduce order and the scale point; write
`docs/gap0.md` with the required vendor surface, the golden formula, the
M grid (176/2539/8368/16384), and a go/no-go. If no hook exists, convert to
a vendor/mcoplib integration request; do not write a hand-rolled CUDA
candidate (rules §3).

Ownership: this is NOT mhc_pre F, NOT rmsnorm_quant/MoE quant, NOT comm C7.
Coordinate with the moe-gemm escalation owner (output-side, additive to
Option B/D). No service/GPU action until the coordinator says so.
