"""P2 candidate: Triton finish kernel for prefill selection writeback.

Faithful port of the nv `finish_prefill_indexer_topk`
(`data/nv_sglang/python/sglang/kernels/ops/attention/dsv4/fp4_indexer.py:27-92`)
without the nv SM90 gate:

  row: load K selected positions (int32/int64, -1 padded), map invalid or
  out-of-range to `length`, sort ascending, valid = idx < min(lens[row],
  length); write raw = idx (or -1) and page = slots[idx] (or -1) at the row's
  token slot. One launch per request/chunk.

This matches metax `write_prefill` (`scoring.py:430-445`):
  idx = idx.sort(); reach = idx < lens; raw = where(reach, idx, -1);
  page = where(reach, slots[idx.clamp_max(lc-1)], -1).

Caller contract: `write_prefill` currently masks -1 to `request.lc` before
calling; the kernel handles raw -1 as well (maps to `length`).
"""
import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["length"])
def _finish_prefill_kernel(
    indices,
    slots,
    tokens,
    lengths,
    raw,
    pages,
    length,
    K: tl.constexpr,
    I0: tl.constexpr,
    I1: tl.constexpr,
    S: tl.constexpr,
    T: tl.constexpr,
    L: tl.constexpr,
    R0: tl.constexpr,
    R1: tl.constexpr,
    P0: tl.constexpr,
    P1: tl.constexpr,
    WRITE_PAGES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    idx = tl.load(indices + row * I0 + cols * I1, cols < K, -1).to(tl.int32)
    idx = tl.sort(tl.where((idx >= 0) & (idx < length), idx, length), descending=False)
    token = tl.load(tokens + row * T).to(tl.int64)
    visible = tl.minimum(tl.load(lengths + row * L), length)
    valid = (cols < K) & (idx < visible)
    if WRITE_PAGES:
        slot = tl.load(slots + idx * S, valid, -1)
        tl.store(pages + token * P0 + cols * P1, slot, cols < K)
    tl.store(raw + token * R0 + cols * R1, tl.where(valid, idx, -1), cols < K)


def finish_prefill_triton(
    indices: torch.Tensor,
    slots: torch.Tensor,
    tokens: torch.Tensor,
    lengths: torch.Tensor,
    raw_indices: torch.Tensor,
    page_indices,
    length: int,
) -> None:
    rows, k = indices.shape
    if rows and k:
        _finish_prefill_kernel[(rows,)](
            indices,
            slots,
            tokens,
            lengths,
            raw_indices,
            page_indices,
            length,
            k,
            *indices.stride(),
            slots.stride(0),
            tokens.stride(0),
            lengths.stride(0),
            *raw_indices.stride(),
            *(page_indices.stride() if page_indices is not None else (0, 0)),
            page_indices is not None,
            triton.next_power_of_2(k),
            num_warps=4,
        )
