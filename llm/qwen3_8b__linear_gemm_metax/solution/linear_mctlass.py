"""Python wrapper over the MCTlass Base dense bf16 GEMM candidate.

Thin by design: the kernel, its layout contract and its shape guards live in
dense_gemm_mctlass.cu. This module only loads the extension once per device and
exposes the destination-passing call plus a shape guard the benchmark can ask
before dispatching.

Route decision (already established, restated for provenance):
  * MCTlassEx was checked first. /opt/maca/include/mctlassEx/mctlassEx.h exposes
    only ContiguousGrouped / GroupGemm / FuseMoe / Scaled descriptors -- no plain
    dense bf16 GEMM API -- so Ex has no exact match for this contract.
  * MCTlass Base ``MacaGemmGrouped`` is therefore used, with LayoutA=RowMajor,
    LayoutB=ColumnMajor, which is exactly torch's F.linear memory layout
    (x is (M,K) row-major, weight is (N,K) row-major == (K,N) column-major).
  * For that layout pair the SDK instantiates exactly ONE threadblock tile:
    128x128x128. See docs/results.md for the header citations.
"""

from __future__ import annotations

import functools

import torch

from . import build


@functools.lru_cache(maxsize=None)
def _module(device_index: int):
    return build.load(device_index)


def _dev(x: torch.Tensor) -> int:
    return x.device.index if x.device.index is not None else torch.cuda.current_device()


@functools.lru_cache(maxsize=4096)
def _cpp_guard(M: int, N: int, K: int, device_index: int) -> bool:
    # Memoized so the hot path does not pay a pybind round-trip per call for a
    # shape answer that cannot change.
    return bool(_module(device_index).mctlass_supported(M, N, K))


def supported(x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor) -> bool:
    """Shape/dtype/layout guard for the single instantiated specialization.

    N % 4 and K % 8 are hard requirements of the vectorized epilogue/mainloop.
    The SDK's can_implement() unconditionally returns kSuccess for this kernel,
    so the guard has to live here: violating those alignments produces wrong
    tails or a GPU memory trap, not an error code.
    """
    if x.dim() != 2 or weight.dim() != 2 or out.dim() != 2:
        return False
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16 or out.dtype != torch.bfloat16:
        return False
    if not (x.is_cuda and weight.is_cuda and out.is_cuda):
        return False
    M, K = x.shape
    N, Kw = weight.shape
    if Kw != K or M == 0 or N == 0 or K == 0:
        return False
    if tuple(out.shape) != (M, N):
        return False
    # Unit inner stride: the kernel indexes raw pointers with a leading
    # dimension, so a non-contiguous inner axis would silently read garbage.
    if x.stride(1) != 1 or weight.stride(1) != 1 or out.stride(1) != 1:
        return False
    if N % 4 != 0 or K % 8 != 0:
        return False
    return _cpp_guard(M, N, K, _dev(x))


def linear_candidate(x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """out <- x @ weight.T via MCTlass Base. Caller owns ``out``; nothing is
    allocated here. Caller must have checked supported() first."""
    _module(_dev(x)).linear_mctlass(x, weight, out)
    return out


def kernel_info() -> dict:
    """Tile/warp/thread facts read out of the instantiated C++ type."""
    m = _module(torch.cuda.current_device())
    tm, tn, tk, wm, wn, wk, threads, tag = m.probe_kernel_info()
    return {
        "threadblock_tile": [tm, tn, tk],
        "warp_tile": [wm, wn, wk],
        "threads_per_block": threads,
        "maca_special_tag": bool(tag),
    }


def grid_for(M: int, N: int, K: int) -> list[int]:
    """Host-side mirror of the grid MacaGemmGroupedBase::run() launches."""
    return list(_module(torch.cuda.current_device()).probe_grid(M, N, K))
