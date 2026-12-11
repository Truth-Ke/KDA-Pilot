"""Equivalence + timing: topk_among_blocks flat.topk vs the JIT replacement.

The tree function keeps the candidate gather and the position mapping; only the
flat top-k changes (topk_transform_paged_v2 under SGLANG_OPT_DSV4_CAND_TOPK_JIT).
Acceptance: same selected-position value multiset, same -1 underfill count,
ties/NaN/underfill covered, flag-off matches the frozen reference.
"""
import json
import math
import os
import time

os.environ["SGLANG_OPT_DSV4_CAND_TOPK_JIT"] = "1"

import torch
import torch.nn.functional as F

from sglang.kernels.ops.attention.dsv4 import candidate_blocks as CB
from sglang.kernels.ops.attention.dsv4.candidate_blocks import (
    select_candidate_block_mask,
    topk_among_blocks,
)

LMAX = 1_000_448
TOPK_BLOCKS = 2048
BLOCK = 8
dev = torch.device("cuda:0")


def old_topk_among_blocks(scores, lens, blocks, k, block_size):
    """Frozen copy of the deployed torch implementation."""
    rows, width = scores.shape
    n = blocks.shape[1]
    if width == 0 or n == 0:
        return torch.full((rows, k), -1, dtype=torch.int64, device=scores.device)
    if width % block_size:
        scores = F.pad(scores, (0, -width % block_size), value=-torch.inf)
    num_blocks = scores.shape[1] // block_size
    by_block = scores.unflatten(1, (num_blocks, block_size))
    blocks64 = blocks.to(torch.int64)
    ids = blocks64.clamp(0, num_blocks - 1)
    candidates = by_block.gather(1, ids[:, :, None].expand(rows, n, block_size))
    offsets = torch.arange(block_size, device=scores.device, dtype=lens.dtype)
    room = lens[:, None] - blocks64 * block_size
    drop = (offsets[None, None, :] >= room[:, :, None]) | (blocks64 < 0)[:, :, None]
    candidates.masked_fill_(drop, -torch.inf)
    flat = candidates.flatten(1)
    top = flat.topk(min(k, flat.shape[1]), dim=-1, sorted=False)
    block_of_pick = top.indices // block_size
    picked = blocks64.gather(1, block_of_pick) * block_size + (
        top.indices - block_of_pick * block_size
    )
    picked = picked.masked_fill(top.values == -torch.inf, -1)
    if picked.shape[1] < k:
        picked = F.pad(picked, (0, k - picked.shape[1]), value=-1)
    return picked


def make_case(name, rows, lens_list, kind, k, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    if kind == "continuous":
        s = torch.randn((rows, LMAX), generator=g)
    elif kind == "quant":
        s = torch.randint(-128, 128, (rows, LMAX), generator=g).float()
    elif kind == "nan":
        s = torch.randn((rows, LMAX), generator=g)
        s[:, ::997] = float("nan")
    else:
        s = torch.randint(0, 8, (rows, LMAX), generator=g).float()
    s = s.to(dev)
    cols = torch.arange(LMAX, device=dev)
    lens = torch.tensor(lens_list, dtype=torch.int64, device=dev)
    scores = s.masked_fill(cols[None, :] >= lens[:, None], -float("inf"))
    blocks, _ = select_candidate_block_mask(scores, lens, TOPK_BLOCKS, BLOCK)
    return scores, lens, blocks, k


def values_of(scores, picked):
    reach = picked >= 0
    cols = picked.clamp(0, scores.shape[1] - 1)
    vals = torch.gather(scores, 1, cols)
    vals = torch.where(reach, vals, torch.full_like(vals, -float("inf")))
    return vals


def nan_equal(a, b):
    return (a.shape == b.shape and a.dtype == b.dtype
            and torch.equal(torch.nan_to_num(a, nan=float("inf")),
                            torch.nan_to_num(b, nan=float("inf"))))


def timeit(fn, iters=5):
    fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e3


def run_case(name, rows, lens_list, kind, k, seed):
    scores, lens, blocks, k = make_case(name, rows, lens_list, kind, k, seed)
    po = old_topk_among_blocks(scores, lens, blocks, k, BLOCK)
    pn = topk_among_blocks(scores, lens, blocks, k, BLOCK)
    os.environ["SGLANG_OPT_DSV4_CAND_TOPK_JIT"] = "0"
    p_off = topk_among_blocks(scores, lens, blocks, k, BLOCK)
    os.environ["SGLANG_OPT_DSV4_CAND_TOPK_JIT"] = "1"
    vo = values_of(scores, po)
    vn = values_of(scores, pn)
    vo_s = torch.sort(torch.nan_to_num(vo, nan=float("inf")), 1).values
    vn_s = torch.sort(torch.nan_to_num(vn, nan=float("inf")), 1).values
    rec = {
        "name": name, "rows": rows, "k": k,
        "lens": [int(lens.min()), int(lens.max())], "kind": kind,
        "pos_set_equal": bool(torch.equal(
            torch.sort(po, 1).values, torch.sort(pn, 1).values)),
        "value_multiset_equal": bool(nan_equal(vo_s, vn_s)),
        "neg1_old": int((po < 0).sum()), "neg1_new": int((pn < 0).sum()),
        "flag_off_matches_old": bool(torch.equal(po, p_off)),
        "ms_old": round(timeit(lambda: old_topk_among_blocks(
            scores, lens, blocks, k, BLOCK)), 4),
        "ms_new": round(timeit(lambda: topk_among_blocks(
            scores, lens, blocks, k, BLOCK)), 4),
    }
    rec["speedup"] = round(rec["ms_old"] / rec["ms_new"], 2)
    del scores
    torch.cuda.empty_cache()
    return rec


def run_prefill_consume_case(name, rows, width, k, seed, calls=56):
    """Prefill-consume source shape (the subagent's [~180, 8384], k=512)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    s = torch.randn((rows, width), generator=g).to(dev)
    lo = max(1, width - 384)
    lens = torch.randint(lo, width + 1, (rows,), generator=g).to(dev)
    cols = torch.arange(width, device=dev)
    scores = s.masked_fill(cols[None, :] >= lens[:, None], -float("inf"))
    blocks, _ = select_candidate_block_mask(scores, lens, TOPK_BLOCKS, BLOCK)
    po = old_topk_among_blocks(scores, lens, blocks, k, BLOCK)
    pn = topk_among_blocks(scores, lens, blocks, k, BLOCK)
    os.environ["SGLANG_OPT_DSV4_CAND_TOPK_JIT"] = "0"
    p_off = topk_among_blocks(scores, lens, blocks, k, BLOCK)
    vo = values_of(scores, po)
    vn = values_of(scores, pn)
    vo_s = torch.sort(torch.nan_to_num(vo, nan=float("inf")), 1).values
    vn_s = torch.sort(torch.nan_to_num(vn, nan=float("inf")), 1).values
    rec = {
        "name": name, "rows": rows, "width": width, "k": k,
        "lens": [int(lens.min()), int(lens.max())],
        "value_multiset_equal": bool(torch.equal(vo_s, vn_s)),
        "neg1_old": int((po < 0).sum()), "neg1_new": int((pn < 0).sum()),
        "flag_off_matches_old": bool(torch.equal(po, p_off)),
    }
    # Before/after counters over one prefill pass (56 calls), wall clock.
    for flag in ("0", "1"):
        os.environ["SGLANG_OPT_DSV4_CAND_TOPK_JIT"] = flag
        topk_among_blocks(scores, lens, blocks, k, BLOCK)
        torch.cuda.synchronize()
        CB._CAND_TOPK_STATS.update({kk: 0 for kk in CB._CAND_TOPK_STATS})
        t0 = time.perf_counter()
        for _ in range(calls):
            topk_among_blocks(scores, lens, blocks, k, BLOCK)
        torch.cuda.synchronize()
        total = (time.perf_counter() - t0) * 1e3
        rec[f"calls_{flag}"] = calls
        rec[f"total_ms_{flag}"] = round(total, 3)
        rec[f"ms_per_call_{flag}"] = round(total / calls, 4)
        rec[f"counters_{flag}"] = dict(CB._CAND_TOPK_STATS)
    rec["speedup"] = round(rec["total_ms_0"] / rec["total_ms_1"], 2)
    os.environ["SGLANG_OPT_DSV4_CAND_TOPK_JIT"] = "1"
    del scores
    torch.cuda.empty_cache()
    return rec


def main():
    out = {"cases": []}
    cases = [
        ("dense_8192", 60, [8192] * 60, "continuous", 512, 31),
        ("dense_8192_quant", 60, [8192] * 60, "quant", 512, 32),
        ("dense_8192_ties", 60, [8192] * 60, "ties", 512, 33),
        ("dense_131072", 60, [131072] * 60, "continuous", 512, 34),
        ("dense_nan", 8, [8192] * 8, "nan", 512, 35),
        ("underfill_k1024_lens512", 8, [512] * 8, "continuous", 1024, 36),
        ("zero_len", 4, [0, 7, 8, 4096], "continuous", 512, 37),
    ]
    for name, rows, lens, kind, k, seed in cases:
        rec = run_case(name, rows, lens, kind, k, seed)
        out["cases"].append(rec)
        print(rec, flush=True)
    pre = run_prefill_consume_case("prefill_consume_180x8384", 180, 8384, 512, 41)
    out["cases"].append(pre)
    print(pre, flush=True)
    out["all_pass"] = all(
        c["value_multiset_equal"] and c["neg1_old"] == c["neg1_new"]
        and c["flag_off_matches_old"] for c in out["cases"])
    json.dump(out, open("runs/run_dev_stopwindow/check_jit_consume.json", "w"),
              indent=2)
    print(json.dumps({"all_pass": out["all_pass"]}))


if __name__ == "__main__":
    main()
