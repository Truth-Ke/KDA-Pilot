"""Deployed baseline: the current 0.5.22 prefill path, two kernels.

    y     = sgl_kernel.rmsnorm(x, w, eps)          # flashinfer MACA kernel
    q, s  = per_token_quant_int8(y)                # Triton reciprocal-multiply

Both call sites are the same ones `RMSNorm.forward_cuda` (non-fused) and
`CompressedTensorsW8A8Int8.apply_weights` use in `/root/metax_sglang/python`.
"""

from __future__ import annotations

import torch

import sgl_kernel
from sglang.kernels.ops.quantization.int8_kernel import per_token_quant_int8

BASELINE_CLASS = "deployed-sglang-separate"


def run(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-20):
    y = sgl_kernel.rmsnorm(x, w, eps)
    q, s = per_token_quant_int8(y)
    return q, s, y


def describe() -> dict:
    return {
        "class": BASELINE_CLASS,
        "rmsnorm": "sgl_kernel.rmsnorm -> flashinfer::norm::RMSNormKernelOptimizedDynamic",
        "quant": "sglang.kernels.ops.quantization.int8_kernel.per_token_quant_int8",
        "kernel_launches_per_call": 2,
        "quant_arithmetic": "absmax=max(max|x|,1e-10); scale=absmax/127; "
                            "q=round_half_away(x*(127/absmax))",
    }
