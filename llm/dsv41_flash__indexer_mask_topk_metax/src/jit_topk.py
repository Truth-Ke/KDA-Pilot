"""JIT replacements for the two torch-topk candidate-block call sites.

`select_candidate_block_mask` (decode, int8 mask path) runs
`maxima.topk(...)` over a [rows, ceil(lmax/8)] tensor - with lmax = 1,000,448
that is 125,056 keys per row regardless of context, and torch's generic top-k
dominates the sampled window (16.8-19.4 ms GPU + ~32 ms CPU).  The tree already
ships `amax8_varlen` + `topk_transform_paged_v2`, which read each row only up
to its actual block count and are used on the PagedDecodeScores path.

These helpers keep the deployed signatures and semantics:
  * ids int32 [rows, topk_blocks], newest block always kept, -1 past the row's
    finite blocks (unordered);
  * keep bool [rows, ceil(width/block_size)] for the -inf mask consumer;
  * the prefill variant returns [rows, min(topk_blocks, blocks)].

No vendor binaries are touched; both call sites are Python.
"""

from __future__ import annotations

import torch

from sglang.kernels.ops.attention.dsv4.candidate_blocks import (
    amax_topk_blocks,
)

import torch.nn.functional as F


try:  # Triton is present on the target; keep import-time failures local.
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover
    triton = None
    tl = None


if triton is not None:
    @triton.jit
    def _keep_from_ids_kernel(IDS, KEEP, K: tl.constexpr,
                              NBLOCKS: tl.constexpr, BLOCK: tl.constexpr):
        """Scatter published block ids into the one-byte-per-block keep mask."""
        row = tl.program_id(0).to(tl.int64)
        col = tl.arange(0, BLOCK)
        idx = tl.load(IDS + row * K + col, col < K, other=-1)
        tl.store(KEEP + row * NBLOCKS + idx, True, (col < K) & (idx >= 0))


def select_candidate_block_mask_jit(scores: torch.Tensor, lens: torch.Tensor,
                                    topk_blocks: int,
                                    block_size: int = 8):
    """JIT equivalent of select_candidate_block_mask (decode mask path)."""
    assert scores.ndim == 2 and scores.stride(1) == 1
    assert block_size == 8, "amax8_varlen is the 8-wide JIT kernel"
    rows, width = scores.shape
    nblocks = triton.cdiv(width, block_size)
    lens32 = lens.reshape(-1).to(torch.int32)
    nblk = torch.div(lens32 + (block_size - 1), block_size,
                     rounding_mode="floor")
    ids = amax_topk_blocks(scores, lens32, nblk, topk_blocks,
                           max_seq_len=width)
    keep = torch.zeros((rows, nblocks), dtype=torch.bool, device=scores.device)
    if rows:
        _keep_from_ids_kernel[(rows,)](
            ids, keep, ids.shape[1], nblocks,
            triton.next_power_of_2(ids.shape[1]), num_warps=4)
    return ids, keep


def select_candidate_block_ids_jit(logits: torch.Tensor, compress_lens,
                                   topk_blocks: int, block_size: int = 8):
    """JIT equivalent of select_candidate_block_ids (prefill publish path)."""
    width = logits.size(-1)
    pad = -width % block_size
    scores = F.pad(logits, (0, pad), value=-torch.inf) if pad else logits
    # amax8_varlen wants 32-byte (8-float) aligned row starts.
    if scores.stride(0) % block_size:
        scores = scores.contiguous()
    rows = scores.size(0)
    num_blocks = scores.size(1) // block_size
    k = min(topk_blocks, num_blocks)
    if isinstance(compress_lens, int):
        lens32 = torch.full((rows,), compress_lens, dtype=torch.int32,
                            device=scores.device)
    else:
        lens32 = compress_lens.reshape(-1).to(torch.int32).expand(rows)
    nblk = torch.div(lens32 + (block_size - 1), block_size,
                     rounding_mode="floor")
    ids = amax_topk_blocks(scores, lens32, nblk, topk_blocks,
                           max_seq_len=scores.size(1))
    return ids[:, :k]
