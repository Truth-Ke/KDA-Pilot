"""mcTriton RMSNorm candidate for MetaX C500.

Semantics (unchanged from the deployed API):
    out = x * rsqrt(mean(x^2) + eps) * weight, accumulated in FP32,
    with a destination-passing ``out`` and no residual.

Two regimes, two different optimizations
----------------------------------------
1. Large M (prefill): memory-bandwidth bound. One program per row, 4096-wide,
   ``num_warps=4``. C500 measurement: this reaches ~1.38 TB/s, the same rate as
   a pure copy kernel moving the same bytes; ``num_warps=8`` (the naive choice)
   loses ~15% because 512-thread blocks dispatch more slowly and schedule
   worse. Persistent and multi-row-per-program variants were measured and are
   *slower* (they serialize rows behind one reduction); see docs/results.md.

2. Small M (decode): launch-overhead bound. The kernel itself moves 8 KiB and
   costs well under a microsecond, so the entire difference is per-call CPU
   cost. On this container ``kernel[grid](...)`` costs ~13 us per call, while
   the deployed flashinfer C++ path costs ~9.4 us, so a naive mcTriton
   candidate LOSES decode (~0.6x) no matter how good the kernel is. The
   candidate therefore caches the compiled ``CompiledKernel`` and calls its
   launcher directly (~6.5 us), and keeps the per-call Python guard as small as
   safety allows.

Dispatch (see docs/dispatch.md)
-------------------------------
* bf16, 2D contiguous x/out, contiguous weight with numel == N, N == 4096
  (every captured production shape) -> mask-free specialized kernel.
* same contract with any other N <= 16384 -> generic masked kernel (a
  correctness safety net, not a production path).
* everything else (dtype, layout, shape mismatch, device mismatch) -> the
  deployed flashinfer baseline, so an uncovered shape is never wrong, only not
  accelerated.

Alignment is a real precondition on this platform: the deployed flashinfer
kernel hard-faults on a 16-byte-misaligned input because its ``vec_t<8>`` load
assumes alignment (observed: MX "Memory violation (0x4)" inside
RMSNormKernelOptimizedDynamic). Triton likewise specializes codegen on pointer
divisibility, and an alignment-agnostic build is 2x slower at M=8192. The
candidate therefore reads the 16-byte alignment class of every pointer and
keeps it in the launcher cache key, so each call is served by the exact
specialization Triton compiled for it -- aligned inputs get the vectorized
build, misaligned inputs get a correct scalar build instead of a fault.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from baseline.deployed_rmsnorm import rmsnorm_baseline as _deployed_fallback

_BF16 = torch.bfloat16
_MAX_HIDDEN = 16384
# Below this M the launch overhead dominates and the smaller block dispatches
# faster; above it the extra warps are needed to saturate memory. Measured on
# C500: nw=2 wins at M=721, nw=4 wins at M>=1291 (docs/results.md).
_NW_SPLIT = 1024
_NW_SMALL = 2
_NW_LARGE = 4


@triton.jit
def _rmsnorm_4096(X, W, Y, eps, N: tl.constexpr):
    """One program per row; N is a compile-time power of two, so no mask."""
    row = tl.program_id(0)
    cols = tl.arange(0, N)
    x = tl.load(X + row * N + cols).to(tl.float32)
    var = tl.sum(x * x, axis=0) * (1.0 / N)
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(W + cols).to(tl.float32)
    tl.store(Y + row * N + cols, (x * rstd * w).to(Y.dtype.element_ty))


@triton.jit
def _rmsnorm_generic(X, W, Y, N, eps, BLOCK: tl.constexpr, EVEN: tl.constexpr):
    """Contiguous rows of any hidden size; masked unless N is a power of two."""
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    if EVEN:
        x = tl.load(X + row * N + cols).to(tl.float32)
    else:
        x = tl.load(X + row * N + cols, mask=cols < N, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    if EVEN:
        w = tl.load(W + cols).to(tl.float32)
    else:
        w = tl.load(W + cols, mask=cols < N, other=0.0).to(tl.float32)
    y = x * rstd * w
    if EVEN:
        tl.store(Y + row * N + cols, y.to(Y.dtype.element_ty))
    else:
        tl.store(Y + row * N + cols, y.to(Y.dtype.element_ty), mask=cols < N)


# (shape, device, x%16, w%16, y%16) -> launch descriptor.
# Bounded by the shape set, not by call count.
_launchers: dict[tuple, tuple] = {}

# torch.cuda.current_stream() costs ~4.2 us on this MACA build -- more than the
# whole kernel launch. The raw-stream getter returns the same handle for
# ~0.08 us and is what Inductor uses for the same reason.
_raw_stream = torch._C._cuda_getCurrentRawStream


def _contract_ok(x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor) -> bool:
    """The captured ABI, checked with one C-level attribute read per fact.

    Returns False for anything the compiled kernel is not valid for; the
    caller then uses the deployed baseline. This is the single source of truth
    for the dispatch decision: ``supported()`` is defined in terms of it, and
    the hot path calls it directly.
    """
    if x.dtype is not _BF16 or weight.dtype is not _BF16 or out.dtype is not _BF16:
        return False
    shape = x.shape
    if len(shape) != 2 or out.shape != shape or weight.numel() != shape[1]:
        return False
    return x.is_contiguous() and out.is_contiguous() and weight.is_contiguous()


def _build(x, weight, out, eps):
    """Compile/capture the matching kernel and cache its launch descriptor.

    Cache-miss path only: the hot path never re-checks these facts.
    """
    if x.device.type != "cuda" or x.device != weight.device or x.device != out.device:
        return None
    M, N = x.shape
    if N <= 0 or N > _MAX_HIDDEN:
        return None
    nw = _NW_SMALL if M < _NW_SPLIT else _NW_LARGE
    specialized = N == 4096
    block = N if specialized else triton.next_power_of_2(N)
    even = block == N
    device_index = x.device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    # First compile must happen in the tensor's device context, or the binary
    # can be built for the wrong card.
    with torch.cuda.device(device_index):
        if specialized:
            kernel = _rmsnorm_4096[(M,)](x, weight, out, eps, N=N, num_warps=nw)
        else:
            kernel = _rmsnorm_generic[(M,)](x, weight, out, N, eps,
                                            BLOCK=block, EVEN=even, num_warps=nw)
    entry = (kernel.run, kernel.function, kernel.packed_metadata, M,
             device_index, specialized, N, block, even)
    key = (x.shape, x.device, x.data_ptr() & 15, weight.data_ptr() & 15,
           out.data_ptr() & 15)
    _launchers[key] = entry
    return entry


def rmsnorm_candidate(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    out: torch.Tensor,
) -> torch.Tensor:
    """out = x * rsqrt(mean(x^2) + eps) * weight, FP32 accumulation."""
    if not _contract_ok(x, weight, out):
        # Uncovered shape/dtype/layout: keep the deployed implementation.
        return _deployed_fallback(x, weight, eps, out)

    # Alignment class is part of the key: Triton's binder specializes codegen
    # on pointer divisibility, so a hit is valid for exactly this build.
    entry = _launchers.get((x.shape, x.device, x.data_ptr() & 15,
                            weight.data_ptr() & 15, out.data_ptr() & 15))
    if entry is None:
        entry = _build(x, weight, out, eps)
        if entry is None:
            return _deployed_fallback(x, weight, eps, out)

    run, function, packed_metadata, grid, device_index, specialized, n, block, even = entry
    if specialized:
        run(grid, 1, 1, _raw_stream(device_index), function, packed_metadata,
            None, None, None,
            x, weight, out, eps, block)
    else:
        run(grid, 1, 1, _raw_stream(device_index), function, packed_metadata,
            None, None, None,
            x, weight, out, n, eps, block, even)
    return out


def supported(x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor) -> bool:
    """Would rmsnorm_candidate accelerate this call instead of falling back?

    Diagnostic only (correctness harness route labels); never on the hot path.
    """
    if not _contract_ok(x, weight, out):
        return False
    if x.device.type != "cuda" or x.device != weight.device or x.device != out.device:
        return False
    N = x.shape[1]
    return 0 < N <= _MAX_HIDDEN
