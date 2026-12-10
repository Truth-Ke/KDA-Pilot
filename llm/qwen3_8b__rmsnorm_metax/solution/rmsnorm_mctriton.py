"""mcTriton RMSNorm candidate for MetaX C500.

Two things are optimized here, and they matter in different regimes:

1. Kernel: one program per row, FP32 accumulation, mask elided when the hidden
   size is exactly the block width. This is what wins on prefill rows, where
   the kernel is memory-bound.

2. Dispatch: the compiled kernel handle is cached and launched directly,
   bypassing Triton's per-call Python binder. On this container the standard
   ``kernel[grid](...)`` path costs ~14 us per call while the deployed
   flashinfer C++ path costs ~9.4 us, so a naive mcTriton candidate LOSES on
   decode no matter how good its kernel is. The direct launch costs ~6.4 us.
   Decode is 82 of 110 captured calls, so this is the dominant win.

The direct launch is only valid for the exact specialization the kernel was
compiled against. The cache key therefore covers everything Triton specializes
on that can vary here: grid extent, hidden size, dtypes, the even/masked
variant, and the 16-byte alignment class of every pointer. A key miss goes
through the normal JIT path, which compiles (or reuses) the right
specialization and hands back the exact CompiledKernel used.

The current stream is read on every call: a cached stream would silently
launch on the wrong stream if the caller switched.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _rmsnorm_kernel(
    X, W, Y,
    stride_x, stride_y,
    N, eps,
    BLOCK: tl.constexpr,
    EVEN: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    if EVEN:
        x = tl.load(X + row * stride_x + cols).to(tl.float32)
    else:
        x = tl.load(X + row * stride_x + cols, mask=cols < N, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    if EVEN:
        w = tl.load(W + cols).to(tl.float32)
    else:
        w = tl.load(W + cols, mask=cols < N, other=0.0).to(tl.float32)
    y = x * rstd * w
    if EVEN:
        tl.store(Y + row * stride_y + cols, y.to(Y.dtype.element_ty))
    else:
        tl.store(Y + row * stride_y + cols, y.to(Y.dtype.element_ty), mask=cols < N)


# num_warps tuned on C500 for hidden 4096: 8 was best or tied across M.
_NUM_WARPS = 8

_launchers: dict[tuple, tuple] = {}
_raw_stream = torch._C._cuda_getCurrentRawStream


def rmsnorm_candidate(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    out: torch.Tensor,
) -> torch.Tensor:
    """out = x * rsqrt(mean(x^2) + eps) * weight, FP32 accumulation."""
    M, N = x.shape
    stride_x = x.stride(0)
    stride_y = out.stride(0)
    device = x.device.index

    # Everything Triton specializes on that can vary here. dtypes are fixed by
    # supported(); BLOCK/EVEN/num_warps are functions of N and a constant.
    # The device index is part of the key: a kernel compiled for one card is
    # not valid on another, and capability must follow the TENSOR's device.
    key = (
        M, N, stride_x, stride_y, device,
        x.data_ptr() % 16 == 0,
        weight.data_ptr() % 16 == 0,
        out.data_ptr() % 16 == 0,
    )
    entry = _launchers.get(key)
    if entry is None:
        block = triton.next_power_of_2(N)
        # First compile must happen in the tensor's device context, or the
        # binary can be built for the wrong card.
        with torch.cuda.device(device):
            kernel = _rmsnorm_kernel[(M,)](
                x, weight, out, stride_x, stride_y, N, eps,
                BLOCK=block, EVEN=(block == N), num_warps=_NUM_WARPS,
            )
        _launchers[key] = (kernel.run, kernel.function, kernel.packed_metadata,
                           block, block == N)
        return out

    run, function, packed_metadata, block, even = entry
    # torch.cuda.current_stream() costs ~4.2 us on this MACA build -- more than
    # the entire kernel launch. _cuda_getCurrentRawStream returns the same
    # handle for ~0.1 us and is what Inductor uses for the same reason.
    run(
        M, 1, 1, _raw_stream(device), function, packed_metadata,
        None, None, None,
        x, weight, out, stride_x, stride_y, N, eps, block, even,
    )
    return out


def supported(x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor) -> bool:
    """Dispatch guard: 2D bf16 with unit inner stride. Anything else falls back
    to the deployed baseline."""
    return (
        x.dim() == 2
        and x.dtype == weight.dtype == out.dtype == torch.bfloat16
        and x.stride(1) == out.stride(1) == weight.stride(0) == 1
    )