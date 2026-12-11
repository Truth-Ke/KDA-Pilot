"""Phase timing + tile tuning for the fused block-select prototype.

Times the keys kernel (maxima + ordered keys [+ keep zero]) and the radix-
select kernel separately, at production rows=60 / captured width 1M for lens
1 (floor) / 8192 / 16376 / 131072.  ``zero_keep=True`` zeroes only the blocks
the row owns inside the keys kernel; ``False`` uses a full torch zeroed mask.
"""
import json
import os

import torch
import triton

from src.fused_block_select import (
    _fused_block_keys_kernel,
    _fused_select_kernel,
    fused_select_candidate_block_mask,
)

LMAX = 1_000_448
TOPK = 2048
dev = torch.device("cuda:0")
RESULTS = []


def build(rows, width, lens_value):
    g = torch.Generator(device="cpu").manual_seed(2000 + lens_value)
    scores = torch.randn((rows, width), generator=g).to(dev)
    lens = torch.full((rows,), lens_value, dtype=torch.int32, device=dev)
    return scores, lens


def timeit(fn, iters=10):
    fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def try_time(name, fn):
    try:
        ms = round(timeit(fn), 4)
        RESULTS.append({"name": name, "ms": ms})
        print(name, ms, flush=True)
        return ms
    except Exception as exc:
        RESULTS.append({"name": name, "error": str(exc)[:160]})
        print(name, "ERROR", str(exc)[:120], flush=True)
        return None


def main():
    for lens_value in (1, 8192, 16376, 131072):
        scores, lens32 = build(60, LMAX, lens_value)
        rows, width = scores.shape
        nb = triton.cdiv(width, 8)
        k = min(TOPK, nb)
        keys = torch.empty((rows, nb), dtype=torch.uint32, device=dev)
        ids = torch.empty((rows, k), dtype=torch.int32, device=dev)
        keep = torch.empty((rows, nb), dtype=torch.bool, device=dev)
        keep32 = keep.view(torch.int32) if nb % 4 == 0 else keep
        try_time(f"torch_zero_full_lens{lens_value}",
                 lambda: keep.zero_())
        for zero_keep in (True, False):
            for tile_b in (512, 1024, 2048):
                for warps in (4, 8):
                    if not zero_keep and (tile_b, warps) != (2048, 4):
                        continue
                    try_time(
                        f"keys_lens{lens_value}_tile{tile_b}_w{warps}_zk{int(zero_keep)}",
                        lambda: _fused_block_keys_kernel[
                            (rows, triton.cdiv(nb, tile_b))](
                            scores, lens32, keys, keep32, nb, width,
                            scores.stride(0), tile_b, 8, 32, zero_keep,
                            num_warps=warps))
        _fused_block_keys_kernel[(rows, triton.cdiv(nb, 512))](
            scores, lens32, keys, keep32, nb, width, scores.stride(0),
            512, 8, 32, True, num_warps=4)
        for chunk in (1024, 2048, 4096):
            for warps in (4, 8, 16):
                try_time(
                    f"select_lens{lens_value}_chunk{chunk}_w{warps}",
                    lambda: _fused_select_kernel[(rows,)](
                        keys, lens32, ids, keep, nb, k, chunk, 32, True,
                        num_warps=warps))
        try_time(
            f"full_lens{lens_value}",
            lambda: fused_select_candidate_block_mask(
                scores, lens32.long(), TOPK, 8, tile_b=2048, chunk=4096,
                key_warps=4, sel_warps=8, zero_keep=True))
        del scores
        torch.cuda.empty_cache()
    json.dump({"results": RESULTS},
              open("runs/run_dev_stopwindow/fused_phases.json", "w"),
              indent=2, default=str)


if __name__ == "__main__":
    main()
