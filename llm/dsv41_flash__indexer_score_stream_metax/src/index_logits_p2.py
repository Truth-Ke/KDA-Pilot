"""P2 gate patch — pass DeepGEMM non-paged MQA ``schedule_meta`` from the call site.

This is a verbatim copy of the deployed ``flat_index_logits_tiles``
(``/root/metax_sglang/python/sglang/kernels/ops/attention/dsv4/index_logits.py``)
with ONE change: when ``pass_schedule_meta`` is true, each int8 MACA tile builds

    deep_gemm.get_mqa_logits_metadata(tile_starts, tile_starts + lengths,
                                      kv_payload_rows, heads)

and passes it as ``schedule_meta=`` to ``int8_mqa_logits``.  With the flag false
the call is byte-identical to the deployed call (``schedule_meta`` absent), so
the same function runs both arms of the A/B.

Recorded per-tile metadata build wall times go into ``meta_times`` (seconds);
``meta_fields`` collects (sparse_qgroup, sparse_max_window, skip_window,
skip_clean) for inspection.
"""
from __future__ import annotations

import inspect
import sys
from typing import Iterator

sys.path.insert(0, "/root/metax_sglang/python")

import torch

from sglang.kernels.ops.attention.dsv4.index_logits import (
    _align_score_rows,
    _max_seqlen_k_kwargs,
    flat_index_logits_rows_per_tile,
)
from sglang.srt.layers.attention.dsv4.index_cache_kind import dsv4_index_cache_kind
from sglang.srt.utils.common import ceil_align, is_maca


def flat_index_logits_tiles_p2(
    *,
    q,
    kv,
    weights,
    starts,
    lengths,
    context_lengths,
    budget_bytes,
    width_align=4,
    pass_schedule_meta=False,
    meta_times=None,
    meta_fields=None,
) -> Iterator:
    kind = dsv4_index_cache_kind()
    if kind.is_fp4:
        from deep_gemm import fp8_fp4_mqa_logits

        rows, heads = q[0].shape[0], q[0].shape[1]
    else:
        from deep_gemm import int8_mqa_logits

        rows, heads = q.shape[0], q.shape[1]
    width = ceil_align(max(context_lengths, default=0), width_align)
    if kind.is_int8 and width % 4:
        width = ceil_align(width, 4)
    if rows == 0 or width == 0:
        return
    rows_per_chunk = flat_index_logits_rows_per_tile(
        rows, width, heads=heads, budget_bytes=budget_bytes
    )
    for offset in range(0, rows, rows_per_chunk):
        tile = slice(offset, min(offset + rows_per_chunk, rows))
        tile_starts = starts[tile]
        if kind.is_fp4:
            yield (
                tile,
                fp8_fp4_mqa_logits(
                    q=(q[0][tile], q[1][tile]),
                    kv=kv,
                    weights=weights[tile],
                    cu_seq_len_k_start=tile_starts,
                    cu_seq_len_k_end=tile_starts + lengths[tile],
                    clean_logits=False,
                    **_max_seqlen_k_kwargs(fp8_fp4_mqa_logits, width),
                ),
            )
            continue
        elif kind.is_int8 and is_maca():
            max_seqlen_k = (
                width
                if (len(context_lengths) > 1 or context_lengths[0] != width)
                else 0
            )
            # ---- P2 change: build and pass the launch-decision table ----
            schedule_meta = None
            if pass_schedule_meta:
                from deep_gemm import get_mqa_logits_metadata

                t0 = torch.cuda.Event(enable_timing=True)
                t1 = torch.cuda.Event(enable_timing=True)
                t0.record()
                schedule_meta = get_mqa_logits_metadata(
                    tile_starts,
                    tile_starts + lengths[tile],
                    kv[0].shape[0],
                    heads,
                )
                t1.record()
                torch.cuda.synchronize()
                if meta_times is not None:
                    meta_times.append(t0.elapsed_time(t1) / 1000.0)
                if meta_fields is not None:
                    meta_fields.append(
                        [
                            int(schedule_meta.sparse_qgroup),
                            int(schedule_meta.sparse_max_window),
                            int(schedule_meta.skip_window),
                            int(schedule_meta.skip_clean),
                        ]
                    )
            # -------------------------------------------------------------
            logits = int8_mqa_logits(
                q[tile],
                kv,
                weights[tile],
                tile_starts,
                tile_starts + lengths[tile],
                clean_logits=False,
                schedule_meta=schedule_meta,
                **_max_seqlen_k_kwargs(int8_mqa_logits, max_seqlen_k),
            )
            aligned = _align_score_rows(logits, width_align)
            del logits
            yield tile, aligned
            del aligned
