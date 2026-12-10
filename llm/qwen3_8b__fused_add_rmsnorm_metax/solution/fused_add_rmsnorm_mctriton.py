"""mcTriton fused-add RMSNorm candidate for MetaX C500.

Contract (matches the deployed FusedAddRMSNormKernel* in the shipped
flashinfer norm.cuh, verified against an fp32 torch oracle):

    s        = float(x) + float(residual)            # fp32 add
    residual = bf16(s)                               # in-place, rounded
    x        = bf16(s * rsqrt(mean(s^2) + eps) * w)  # in-place, fp32 s
                                                     # (pre-rounding variance)

Two things are optimized, mattering in different regimes:

1. Kernel: one program per row, FP32 accumulation, mask elided when the hidden
   size is exactly the block width. This kernel moves ~2x the bytes of plain
   RMSNorm (read x, read residual, write residual, write x), so large-M rows
   are memory-bound and the win there comes from vectorized access, not
   dispatch.

2. Dispatch: the compiled kernel handle is cached and launched directly,
   bypassing Triton's per-call Python binder. Re-verified on this container
   (tests/probe_deployed.py): torch.cuda.current_stream() costs ~4 us while
   torch._C._cuda_getCurrentRawStream costs ~0.1 us for the same handle, and
   kernel[grid](...) costs ~14 us/call vs ~6 us for the cached
   CompiledKernel.run. Decode (M=1) is 5328 of 7272 captured production calls,
   so dispatch is the dominant regime.

The direct launch is only valid for the exact specialization the kernel was
compiled against. The cache key covers everything Triton specializes on that
can vary here: grid extent, hidden size, row strides, device index, and the
16-byte alignment class of every pointer. A key miss goes through the normal
JIT path, which compiles (or reuses) the right specialization and hands back
the exact CompiledKernel used. bound_args INCLUDES the constexpr arguments
(BLOCK, EVEN) in signature order.

The current stream is read on every call: a cached stream would silently
launch on the wrong stream if the caller switched.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _fused_add_rmsnorm_kernel(
    X, R, W,
    stride_x, stride_r,
    N, eps,
    BLOCK: tl.constexpr,
    EVEN: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    if EVEN:
        xv = tl.load(X + row * stride_x + cols).to(tl.float32)
        rv = tl.load(R + row * stride_r + cols).to(tl.float32)
    else:
        m = cols < N
        xv = tl.load(X + row * stride_x + cols, mask=m, other=0.0).to(tl.float32)
        rv = tl.load(R + row * stride_r + cols, mask=m, other=0.0).to(tl.float32)
    s = xv + rv
    # residual <- bf16(x + residual), in place
    if EVEN:
        tl.store(R + row * stride_r + cols, s.to(R.dtype.element_ty))
    else:
        tl.store(R + row * stride_r + cols, s.to(R.dtype.element_ty), mask=cols < N)
    # variance over the fp32 sum BEFORE the bf16 rounding of residual
    var = tl.sum(s * s, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    if EVEN:
        wv = tl.load(W + cols).to(tl.float32)
    else:
        wv = tl.load(W + cols, mask=cols < N, other=0.0).to(tl.float32)
    y = s * rstd * wv
    # x <- bf16(norm(s) * weight), in place
    if EVEN:
        tl.store(X + row * stride_x + cols, y.to(X.dtype.element_ty))
    else:
        tl.store(X + row * stride_x + cols, y.to(X.dtype.element_ty), mask=cols < N)


# num_warps tuned on C500 for hidden 4096 with the 3-tensor fused-add traffic
# (tests/tune_warps.py + tests/tune_midm.py, median of 3 reps; tables in
# docs/run_log.md). Unlike plain RMSNorm (where 8 won), the fused-add kernel
# has a real mid-M occupancy effect: num_warps=2 is ~13% faster at M=721/809
# (reproduced in both sweeps), while 2/4/8 are within noise elsewhere and 16
# is clearly worse. Rule: 2 inside the measured band, 4 outside.
def _num_warps_for(M: int) -> int:
    return 2 if 384 <= M < 1024 else 4

_launchers: dict[tuple, tuple] = {}
_raw_stream = torch._C._cuda_getCurrentRawStream


def fused_add_rmsnorm_candidate(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> None:
    """In-place: residual <- bf16(x+residual); x <- bf16(rmsnorm(x+residual)*w)."""
    M, N = x.shape
    stride_x = x.stride(0)
    stride_r = residual.stride(0)
    device = x.device.index

    # Everything Triton specializes on that can vary here. dtypes are fixed by
    # supported(); BLOCK/EVEN are functions of N, num_warps a function of M --
    # all covered by the key. The device index is part of the key: a kernel
    # compiled for one card is not valid on another, and capability must follow
    # the TENSOR's device.
    key = (
        M, N, stride_x, stride_r, device,
        x.data_ptr() % 16 == 0,
        residual.data_ptr() % 16 == 0,
        weight.data_ptr() % 16 == 0,
    )
    entry = _launchers.get(key)
    if entry is None:
        block = triton.next_power_of_2(N)
        # First compile must happen in the tensor's device context, or the
        # binary can be built for the wrong card. This call also launches the
        # kernel on the real arguments, so the mutation happens exactly once.
        with torch.cuda.device(device):
            kernel = _fused_add_rmsnorm_kernel[(M,)](
                x, residual, weight, stride_x, stride_r, N, eps,
                BLOCK=block, EVEN=(block == N), num_warps=_num_warps_for(M),
            )
        _launchers[key] = (kernel.run, kernel.function, kernel.packed_metadata,
                           block, block == N)
        return

    run, function, packed_metadata, block, even = entry
    # torch.cuda.current_stream() costs ~4 us on this MACA build -- more than
    # the entire kernel launch. _cuda_getCurrentRawStream returns the same
    # handle for ~0.1 us and is what Inductor uses for the same reason.
    run(
        M, 1, 1, _raw_stream(device), function, packed_metadata,
        None, None, None,
        x, residual, weight, stride_x, stride_r, N, eps, block, even,
    )


def supported(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor) -> bool:
    """Dispatch guard: 2D bf16, contiguous x/residual, unit-stride weight.
    Anything else falls back to the deployed baseline. Exact x/residual
    aliasing is allowed only because the deployed kernel and this kernel
    provably agree on it (both load the row before either store; verified in
    bench/correctness.py). Partial overlap is a race in BOTH implementations
    and never occurs in the captured deployment."""
    return (
        x.dim() == 2
        and x.dtype == residual.dtype == weight.dtype == torch.bfloat16
        and x.is_contiguous()
        and residual.is_contiguous()
        and weight.stride(0) == 1
        and x.shape == residual.shape
    )
