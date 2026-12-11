"""P0c candidate: mcoplib AOT `fast_topk` prefill publish block selection.

Install at:
  python/sglang/srt/layers/attention/dsv4/v41_indexer/publish_fast_topk.py

Call from `_publish_tile_blocks` (dense_blocks.py) before the per-request
torch loop:

    lens = data.compress_lens[tile]
    if publish_tile_blocks_aot(logits, lens, blocks, block_size=block_size):
        return
    ... existing per-request loop ...

Env (default OFF):
  SGLANG_OPT_DSV4_PUBLISH_FAST_TOPK=1
  SGLANG_OPT_DSV4_PUBLISH_FAST_TOPK_LOG=1   # optional atexit counter log

Path: `amax8_varlen(logits, lens)` builds the per-row block maxima (newest
block +inf) -> one `torch.ops.sgl_kernel.fast_topk` (mcoplib AOT, TopK=2048:
naive select-all when length<=2048, exact radix above) -> copy the first
`blocks.shape[1]` ids into the publish buffer. No per-request Python loop, no
JIT candidate-topk path (`SGLANG_OPT_DSV4_CAND_TOPK_JIT` is banned).

Guard/fallback: block_size==8, width%8==0, contiguous scores/blocks, lens
length==rows, block budget<=2048, AOT op available; otherwise return False
and the caller runs the deployed torch loop. Counters:
_AOT_PUBLISH_STATS = {fast, fallback, guard_fail}.
"""
from __future__ import annotations

import atexit
import os

import torch

from sglang.kernels.ops.attention.dsv4.candidate_blocks import amax8_varlen

_ENV = "SGLANG_OPT_DSV4_PUBLISH_FAST_TOPK"
_LOG_ENV = "SGLANG_OPT_DSV4_PUBLISH_FAST_TOPK_LOG"
_TOPK = 2048
_AOT_PUBLISH_STATS = {"fast": 0, "fallback": 0, "guard_fail": 0}
_SCRATCH: dict = {}


def _truthy(value) -> bool:
    return value is not None and str(value).lower() in ("1", "true", "yes", "on")


def enabled() -> bool:
    """Env gate; falls back to os.getenv if the EnvBool patch is absent."""
    try:
        from sglang.srt.environ import envs

        return bool(envs.SGLANG_OPT_DSV4_PUBLISH_FAST_TOPK.get())
    except Exception:
        return _truthy(os.getenv(_ENV))


def stats() -> dict:
    return dict(_AOT_PUBLISH_STATS)


def _ensure_op() -> bool:
    try:
        import sgl_kernel  # noqa: F401  (registers torch.ops.sgl_kernel)
    except Exception:
        return False
    return hasattr(torch.ops.sgl_kernel, "fast_topk")


def publish_tile_blocks_aot(
    logits: torch.Tensor,
    lens: torch.Tensor,
    blocks: torch.Tensor,
    *,
    block_size: int = 8,
) -> bool:
    """Fill `blocks` with block ids via the AOT fast_topk; True if it ran.

    `logits` is fp32 [rows, width], `lens` int32 [rows], `blocks` int32
    [rows, budget] pre-filled -1. Returns False for env-off/guard-fail so the
    caller can run the deployed torch path.
    """
    if not enabled():
        return False

    rows, width = logits.shape
    budget = blocks.shape[1]
    if (
        block_size != 8
        or rows == 0
        or width == 0
        or width % 8
        or logits.stride(1) != 1
        or blocks.stride(1) != 1
        or lens.numel() != rows
        or blocks.shape[0] != rows
        or budget > _TOPK
        or not _ensure_op()
    ):
        _AOT_PUBLISH_STATS["guard_fail"] += 1
        _AOT_PUBLISH_STATS["fallback"] += 1
        return False

    lens32 = lens.to(torch.int32)
    nkeys = -(-width // 8)
    # 4-float row-stride padding required by the v2 top-k layout.
    keys = logits.new_empty(rows, -(-nkeys // 4) * 4)
    amax8_varlen(logits, lens32, out=keys)  # topk=0: never skips a row
    nblk = torch.div(lens32 + 7, 8, rounding_mode="floor")

    key = (rows, str(logits.device))
    scratch = _SCRATCH.get(key)
    if scratch is None:
        scratch = torch.empty((rows, _TOPK), dtype=torch.int32,
                              device=logits.device)
        _SCRATCH[key] = scratch
    torch.ops.sgl_kernel.fast_topk(keys, scratch, nblk, None)
    blocks.copy_(scratch[:, :budget])
    _AOT_PUBLISH_STATS["fast"] += 1
    return True


def _log_stats() -> None:
    if _truthy(os.getenv(_LOG_ENV)):
        print(f"[AOT_PUBLISH_FAST_TOPK] {stats()}", flush=True)


atexit.register(_log_stats)
