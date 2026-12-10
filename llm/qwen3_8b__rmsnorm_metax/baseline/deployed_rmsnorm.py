"""Task-local adapter for the DEPLOYED MetaX RMSNorm baseline.

Baseline kind: **binary / API baseline**.

The deployed call chain is:

    RMSNorm.forward_cuda -> sglang.srt.layers.layernorm.rmsnorm
      (= torch.ops.sglang.rmsnorm) -> flashinfer.norm.rmsnorm
      -> flashinfer.norm._rmsnorm_impl -> AOT flashinfer/data/aot/norm/norm.so

This adapter calls ``flashinfer.norm.rmsnorm``, which is the deployed
implementation one hop below SGLang's registered custom op. The torch
custom-op wrapper is deliberately excluded on BOTH sides: the candidate is
also called at library level, so wrapper overhead is symmetric. Importing
sglang here would violate the task-local isolation rule.

The running kernel is the AOT-prebuilt ``norm.so``, not a JIT build. The
source ships in the wheel (data/csrc/norm.cu, data/include/flashinfer/norm.cuh)
but is not what executes, so this is NOT a source baseline.

No tensor is allocated here: the caller passes a preallocated ``out``.
"""

from __future__ import annotations

import torch
from flashinfer.norm import rmsnorm as _flashinfer_rmsnorm


def rmsnorm_baseline(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    out: torch.Tensor,
) -> torch.Tensor:
    # enable_pdl is accepted by the API and forced to False on MetaX.
    return _flashinfer_rmsnorm(x, weight, eps, out, False)


def loaded_binary_path() -> str:
    """Provenance: the .so that actually backs this call, read from the live
    process map rather than guessed from the package layout."""
    try:
        with open("/proc/self/maps", encoding="utf-8") as handle:
            for line in handle:
                if "flashinfer" in line and line.rstrip().endswith(".so"):
                    return line.split()[-1]
    except OSError:
        pass
    return "unknown"