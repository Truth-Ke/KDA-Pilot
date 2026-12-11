"""CUDA-graph timing of the fused block-select prototype (production regime).

Eager launch overhead (~35-50 us/launch from Python) swamps these small
decode-size kernels, so every measurement captures REPEAT kernel launches in
one graph and divides.  Also captures the deployed torch path and the fused
op's lens=1 floor (same grids, minimal work).
"""
import json
import os

import torch
import triton

from sglang.kernels.ops.attention.dsv4.candidate_blocks import (
    select_candidate_block_mask,
)

from src.fused_block_select import (
    _fused_block_keys_kernel,
    _fused_select_kernel,
    fused_select_candidate_block_mask,
)

LMAX = 1_000_448
TOPK = 2048
REPS = 10
dev = torch.device("cuda:0")
RESULTS = []


def build(rows, width, lens_value):
    g = torch.Generator(device="cpu").manual_seed(2000 + lens_value)
    scores = torch.randn((rows, width), generator=g).to(dev)
    lens = torch.full((rows,), lens_value, dtype=torch.int32, device=dev)
    return scores, lens


def graph_us(fn, reps=REPS):
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps):
            fn()
    torch.cuda.synchronize()
    vals = []
    for _ in range(5):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        g.replay()
        e.record()
        torch.cuda.synchronize()
        vals.append(s.elapsed_time(e))
    vals.sort()
    return vals[len(vals) // 2] * 1e3 / reps  # us per call


def try_graph(name, fn):
    try:
        us = round(graph_us(fn), 2)
        RESULTS.append({"name": name, "us": us})
        print(name, us, flush=True)
    except Exception as exc:
        RESULTS.append({"name": name, "error": str(exc)[:200]})
        print(name, "ERROR", str(exc)[:120], flush=True)


def main():
    for lens_value in (32768, 65536):
        scores, lens32 = build(60, LMAX, lens_value)
        rows, width = scores.shape
        nb = triton.cdiv(width, 8)
        k = min(TOPK, nb)
        keys = torch.empty((rows, nb), dtype=torch.uint32, device=dev)
        ids = torch.empty((rows, k), dtype=torch.int32, device=dev)
        keep = torch.empty((rows, nb), dtype=torch.bool, device=dev)
        keep32 = keep.view(torch.int32) if nb % 4 == 0 else keep

        def reference():
            return select_candidate_block_mask(scores, lens32.long(), TOPK, 8)

        try_graph(f"ref_deployed_lens{lens_value}", reference)
        for tile_b, warps in ((512, 4), (1024, 8)):
            try_graph(
                f"keys_lens{lens_value}_tile{tile_b}_w{warps}",
                lambda: _fused_block_keys_kernel[
                    (rows, triton.cdiv(nb, tile_b))](
                    scores, lens32, keys, keep32, nb, width,
                    scores.stride(0), tile_b, 8, 32, True, num_warps=warps))
        for chunk, warps in ((2048, 8),):
            try_graph(
                f"select_lens{lens_value}_chunk{chunk}_w{warps}",
                lambda: _fused_select_kernel[(rows,)](
                    keys, lens32, ids, keep, nb, k, chunk, 32, True,
                    num_warps=warps))
        for tile_b, kw in ((512, 4), (1024, 8)):
            try_graph(
                f"full_lens{lens_value}_tile{tile_b}_w{kw}",
                lambda: fused_select_candidate_block_mask(
                    scores, lens32.long(), TOPK, 8, tile_b=tile_b, chunk=2048,
                    key_warps=kw, sel_warps=8, zero_keep=True))
        del scores
        torch.cuda.empty_cache()
    json.dump({"results": RESULTS},
              open("runs/run_dev_stopwindow/fused_graph_32k_64k.json", "w"),
              indent=2, default=str)


if __name__ == "__main__":
    main()
