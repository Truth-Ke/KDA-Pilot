"""P0b candidate: tile-level prefill publish block selection.

Replaces the per-request Python loop in
`srt/layers/attention/dsv4/v41_indexer/dense_blocks.py::_publish_tile_blocks`
with one `amax8_varlen` (block maxima over the whole tile, newest block +inf)
plus one `topk_transform_ragged_v2` (top-k block ids per row, no sort needed:
the metax consumer gathers by id).

Call-site integration sketch (not applied to the deployed tree):

    def _publish_tile_blocks(...):
        lens = data.compress_lens[tile].to(torch.int32)
        if envs.SGLANG_OPT_DSV4_CAND_TOPK_JIT.get():
            keys = _publish_keys(tile_logits, lens)
            topk_transform_ragged_v2(keys, nblk, out_offsets=zeros,
                                     out_indices=blocks[tile])
            return
        ... existing per-request loop ...

Notes / contract:
- `amax8_varlen` must use topk=0 (default): with topk>0 rows having <= topk
  blocks are skipped and their keys stay uninitialized.
- keys row stride is padded to a multiple of 4 floats (same rule as
  `_select_candidate_block_ids_jit`).
- `topk_transform_ragged_v2` writes in place into the keys buffer (masks the
  <=3 columns an aligned read base pulls in).
- `out_indices` width is the global block budget
  min(topk_blocks, ceil(max_lens/8)); each tile writes only its rows.
- finite scores only (production int8 logits are finite); NaN semantics are
  not replicated here.
"""
from typing import Optional

import torch

from sglang.kernels.ops.attention.dsv4.candidate_blocks import amax8_varlen
from sglang.kernels.ops.attention.dsv4.topk import topk_transform_ragged_v2

BLOCK_SIZE = 8


def publish_tile_blocks_fast(
    logits: torch.Tensor,
    lens: torch.Tensor,
    blocks: torch.Tensor,
    *,
    block_size: int = BLOCK_SIZE,
    out_offsets: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fill `blocks` (int32 [rows, budget], -1 pre-init) with each row's
    top-`budget` block ids over its first `lens[row]` scores.

    `logits` is fp32 [rows, width], width % block_size == 0, row-contiguous.
    Returns `blocks` (same tensor, written in place by the ragged top-k).
    """
    assert block_size == BLOCK_SIZE, "amax8_varlen is 8-wide"
    rows, width = logits.shape
    assert width % block_size == 0
    assert lens.numel() == rows
    assert blocks.shape[0] == rows
    assert logits.stride(1) == 1 and blocks.stride(1) == 1
    lens32 = lens.to(torch.int32)
    nkeys = -(-width // block_size)
    # 4-float row-stride padding required by the ragged v2 entry point.
    keys = logits.new_empty(rows, -(-nkeys // 4) * 4)
    amax8_varlen(logits, lens32, out=keys)  # topk=0: never skip a row
    nblk = torch.div(lens32 + (block_size - 1), block_size, rounding_mode="floor")
    if out_offsets is None:
        out_offsets = torch.zeros(rows, dtype=torch.int32, device=logits.device)
    topk_transform_ragged_v2(
        keys, nblk, out_offsets=out_offsets, out_indices=blocks
    )
    return blocks
