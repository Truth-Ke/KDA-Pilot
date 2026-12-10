"""Task-local adapter for the DEPLOYED MetaX fused-add RMSNorm baseline.

Baseline kind: **binary / API baseline**.

The deployed call chain, verified in the installed packages (see
docs/baseline_source.md for versions and the loaded .so):

    RMSNorm.forward_cuda (residual is not None, no quant, no HF cast)
      -> sglang.srt.layers.layernorm.fused_add_rmsnorm
         (module-level name imported at layernorm.py:164:
          ``from sgl_kernel import fused_add_rmsnorm``)
      -> sgl_kernel.elementwise.fused_add_rmsnorm(input, residual, weight, eps,
         enable_pdl=None)   [plain Python wrapper: dtype/dynamo check]
      -> flashinfer.norm.fused_add_rmsnorm  (registered custom op
         "flashinfer::fused_add_rmsnorm", mutates_args=("input", "residual");
         enable_pdl forced to False on MetaX)
      -> get_module_attr("fused_add_rmsnorm") -> AOT flashinfer/data/aot/norm/norm.so

This adapter calls ``sgl_kernel.fused_add_rmsnorm`` -- the EXACT symbol the
capture hooked (sglang.srt.layers.layernorm.fused_add_rmsnorm is that same
function object). SGLang itself is never imported (task-local isolation);
sgl_kernel does not import sglang.

IN-PLACE semantics (from the shipped norm.cuh, FusedAddRMSNormKernel*):
    s        = float(input) + float(residual)          # fp32 add
    residual = bf16(s)                                 # rounded store
    input    = bf16(s * rsqrt(mean(s^2) + eps) * weight)  # fp32 s, pre-rounding
Both buffers are mutated; the return value is None.

No tensor is allocated here. The caller passes the two buffers to mutate.
"""

from __future__ import annotations

import torch
from sgl_kernel import fused_add_rmsnorm as _deployed_fused_add_rmsnorm


def fused_add_rmsnorm_baseline(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> None:
    # enable_pdl left at its default None: the deployed wrapper passes None to
    # flashinfer, which forces False on MetaX. Same as the captured call.
    _deployed_fused_add_rmsnorm(x, residual, weight, eps)


def loaded_binary_path() -> str:
    """Provenance: the .so that actually backs this call, read from the live
    process map rather than guessed from the package layout. Call AFTER the
    first baseline invocation: the AOT module is loaded lazily."""
    try:
        with open("/proc/self/maps", encoding="utf-8") as handle:
            for line in handle:
                if "flashinfer" in line and line.rstrip().endswith(".so"):
                    return line.split()[-1]
    except OSError:
        pass
    return "unknown"
