"""H3: amax8_varlen(topk=2048) + fast_topk + word-granular keep.

`amax8_varlen(topk=k)` skips rows with at most k blocks; `fast_topk` takes its
naive branch for exactly those rows (length <= 2048, positions 0..len-1, -1
pad) and never reads the maxima.  So for the production bucket (lens 16376,
nb=2047) the whole maxima pass is skippable, and for mixed batches only the
long rows pay it.  Compares H2 (topk=0, always compute) vs H3 (topk=2048) and
the deployed torch chain in CUDA-graph replay.
"""
import json
import os

import torch
import triton
import triton.language as tl

import mcoplib.sgl_kernel  # noqa: F401

from sglang.kernels.ops.attention.dsv4.candidate_blocks import (
    _candidate_maxima_kernel,
    _keep_from_ids_kernel,
    amax8_varlen,
    select_candidate_block_mask,
)

LMAX = 1_000_448
TOPK_BLOCKS = 2048
BLOCK = 8
dev = torch.device("cuda:0")
RESULTS = []


@triton.jit
def _keep_zero_words_kernel(KEEP32, LENS, NB4, BLK: tl.constexpr):
    row = tl.program_id(0)
    w = tl.program_id(1) * BLK + tl.arange(0, BLK)
    length = tl.load(LENS + row)
    nb_row = (length + 7) // 8
    tl.store(KEEP32 + row * NB4 + w, 0, (w < NB4) & (w * 4 < nb_row))


def build(rows, width, lens_list, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    scores = torch.randn((rows, width), generator=g).to(dev)
    lens = torch.tensor(lens_list, dtype=torch.int64, device=dev)
    cols = torch.arange(width, device=dev)
    scores = scores.masked_fill(cols[None, :] >= lens[:, None], -float("inf"))
    return scores, lens


def maxima_of(scores, lens):
    rows, width = scores.shape
    nblocks = (width + BLOCK - 1) // BLOCK
    maxima = scores.new_empty((rows, nblocks))
    _candidate_maxima_kernel[(rows, (nblocks + 127) // 128)](
        scores, lens, maxima, width, nblocks, scores.stride(0),
        lens.stride(0), BLOCK, 128, num_warps=4)
    return maxima


def chain(scores, lens, skip_topk):
    rows, width = scores.shape
    nblocks = (width + BLOCK - 1) // BLOCK
    k = min(TOPK_BLOCKS, nblocks)
    lens32 = lens.reshape(-1).to(torch.int32)
    nb_row = ((lens + BLOCK - 1) // BLOCK).to(torch.int32)
    keys = amax8_varlen(scores, lens32, skip_topk)
    ids = torch.empty((rows, k), dtype=torch.int32, device=scores.device)
    torch.ops.sgl_kernel.fast_topk(keys, ids, nb_row, None)
    keep = torch.empty((rows, nblocks), dtype=torch.bool, device=scores.device)
    _keep_zero_words_kernel[(rows, triton.cdiv(nblocks // 4, 1024))](
        keep.view(torch.int32), lens32, nblocks // 4, 1024, num_warps=4)
    _keep_from_ids_kernel[(rows,)](
        ids, keep, k, nblocks, triton.next_power_of_2(k), num_warps=4)
    return ids, keep


def time_graph(fn, reps=10):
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
    return vals[len(vals) // 2] / reps


def keep_prefix_equal(keep_a, keep_b, lens):
    nb_row = (lens + BLOCK - 1) // BLOCK
    cols = torch.arange(keep_a.shape[1], device=lens.device)[None, :]
    valid = cols < nb_row[:, None]
    return int(((keep_a != keep_b) & valid).sum())


def values_at(maxima, ids):
    reach = ids >= 0
    cols = ids.clamp(min=0).to(torch.int64)
    v = torch.gather(maxima, 1, cols)
    v = torch.where(reach, v, torch.full_like(v, -float("inf")))
    return torch.nan_to_num(torch.sort(v, 1).values, nan=float("inf"))


def run_case(name, rows, width, lens_list, seed):
    scores, lens = build(rows, width, lens_list, seed)
    maxima = maxima_of(scores, lens)
    os.environ["SGLANG_OPT_DSV4_CAND_TOPK_JIT"] = "0"
    ids_t, keep_t = select_candidate_block_mask(scores, lens, TOPK_BLOCKS, BLOCK)
    t_ref = time_graph(lambda: select_candidate_block_mask(
        scores, lens, TOPK_BLOCKS, BLOCK))
    ids2, keep2 = chain(scores, lens, 0)
    t2 = time_graph(lambda: chain(scores, lens, 0))
    ids3, keep3 = chain(scores, lens, 2048)
    t3 = time_graph(lambda: chain(scores, lens, 2048))
    rec = {
        "name": name, "rows": rows, "width": width,
        "lens": [int(lens.min()), int(lens.max())],
        "h2_ids_equal": bool(torch.equal(torch.sort(ids_t, 1).values,
                                         torch.sort(ids2, 1).values)),
        "h2_values_equal": bool(torch.equal(values_at(maxima, ids_t),
                                            values_at(maxima, ids2))),
        "h2_keep_prefix_mismatch": keep_prefix_equal(keep_t, keep2, lens),
        "h3_ids_equal": bool(torch.equal(torch.sort(ids_t, 1).values,
                                         torch.sort(ids3, 1).values)),
        "h3_values_equal": bool(torch.equal(values_at(maxima, ids_t),
                                            values_at(maxima, ids3))),
        "h3_keep_prefix_mismatch": keep_prefix_equal(keep_t, keep3, lens),
        "ms_torch": round(t_ref, 4), "ms_h2": round(t2, 4), "ms_h3": round(t3, 4),
        "speedup_h2": round(t_ref / t2, 2), "speedup_h3": round(t_ref / t3, 2),
    }
    print(rec, flush=True)
    del scores, maxima
    torch.cuda.empty_cache()
    return rec


def main():
    out = {"cases": []}
    for name, rows, width, lens_list, seed in (
        ("h3_60_lmax_floor_lens1", 60, LMAX, [1] * 60, 60),
        ("h3_60_lmax_lens8192", 60, LMAX, [8192] * 60, 61),
        ("h3_60_lmax_lens16376", 60, LMAX, [16376] * 60, 62),
        ("h3_60_lmax_lens32768", 60, LMAX, [32768] * 60, 66),
        ("h3_60_lmax_lens65536", 60, LMAX, [65536] * 60, 63),
        ("h3_60_lmax_lens131072", 60, LMAX, [131072] * 60, 64),
        ("h3_60_lmax_mixed", 60, LMAX,
         [8192, 16376, 65536, 131072] * 15, 65),
    ):
        out["cases"].append(run_case(name, rows, width, lens_list, seed))
    json.dump(out, open("runs/run_dev_stopwindow/fast_topk_skipshort.json", "w"),
              indent=2, default=str)
    print("DONE")


if __name__ == "__main__":
    main()
