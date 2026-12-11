"""Equivalence + timing: torch-topk call sites vs the JIT replacements.

Compares
  * decode: sglang ...candidate_blocks.select_candidate_block_mask  (old)
            src.jit_topk.select_candidate_block_mask_jit            (new)
  * prefill: ...select_candidate_block_ids (old) vs *_jit (new)
on production-reachable shapes, including heavy ties, zero-length rows and a
1M captured width.  Acceptance: same kept-block value multiset, same -1
underfill count, same downstream selected-score multiset.
"""
import json
import os
import time

# Exercise the flagged path; the dispatcher reads the flag per call.
os.environ["SGLANG_OPT_DSV4_CAND_TOPK_JIT"] = "1"

import torch

import torch.nn.functional as F
import triton

from sglang.kernels.ops.attention.dsv4.candidate_blocks import (
    _candidate_maxima_kernel,
    _publish_candidate_keep_kernel,
    mask_candidate_scores_,
    select_candidate_block_ids,
    select_candidate_block_mask,
)
from sglang.kernels.ops.attention.dsv4.topk import topk_transform_paged

import src.jit_topk as J


# ---- frozen copies of the two torch-topk implementations (references) ----

def old_select_candidate_block_mask(scores, lens, topk_blocks, block_size):
    rows, width = scores.shape
    nblocks = triton.cdiv(width, block_size)
    maxima = scores.new_empty((rows, nblocks))
    _candidate_maxima_kernel[(rows, triton.cdiv(nblocks, 128))](
        scores, lens, maxima, width, nblocks, scores.stride(0), lens.stride(0),
        block_size, 128, num_warps=4)
    top = maxima.topk(min(topk_blocks, nblocks), dim=-1)
    ids = torch.empty_like(top.indices, dtype=torch.int32)
    keep = torch.zeros((rows, nblocks), dtype=torch.bool, device=scores.device)
    k = ids.shape[1]
    if rows and k:
        _publish_candidate_keep_kernel[(rows,)](
            top.indices, top.values, ids, keep, k, nblocks,
            triton.next_power_of_2(k), num_warps=4)
    return ids, keep


def old_select_candidate_block_ids(logits, compress_lens, topk_blocks,
                                   block_size):
    width = logits.size(-1)
    padding = -width % block_size
    scores = F.pad(logits, (0, padding), value=-torch.inf) if padding else logits
    scores = scores.unflatten(-1, (-1, block_size)).amax(dim=-1)
    num_blocks = scores.size(-1)
    last = (compress_lens - 1) // block_size
    scores = scores.masked_fill(
        torch.arange(num_blocks, device=logits.device) == last, torch.inf)
    top = scores.topk(min(topk_blocks, num_blocks), dim=-1)
    return top.indices.to(torch.int32).masked_fill_(~(top.values > -torch.inf), -1)


def values_equal(a, b):
    """Exact equality with NaN treated as a comparable value (both sides)."""
    if a.shape != b.shape:
        return False
    return bool(torch.equal(torch.nan_to_num(a, nan=float("inf")),
                            torch.nan_to_num(b, nan=float("inf"))))

LMAX = 1_000_448
TOPK_BLOCKS = 2048
BLOCK = 8
TOPK = 512
dev = torch.device("cuda:0")


def make_scores(rows, lens, kind, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    if kind == "continuous":
        s = torch.randn((rows, LMAX), generator=g)
    elif kind == "quant":
        s = torch.randint(-128, 128, (rows, LMAX), generator=g).float()
    elif kind == "nan":
        s = torch.randn((rows, LMAX), generator=g)
        s[:, ::997] = float("nan")
    else:  # heavy ties: one of 8 values
        s = torch.randint(0, 8, (rows, LMAX), generator=g).float()
    s = s.to(dev)
    cols = torch.arange(LMAX, device=dev)
    return s.masked_fill(cols[None, :] >= lens[:, None], -float("inf"))


def block_values(scores, ids):
    """Actual block maxima (finite) of the valid ids, as a sorted multiset."""
    rows, _ = scores.shape
    out = []
    for r in range(rows):
        v = ids[r]
        v = v[v >= 0]
        if v.numel():
            b = scores[r].unflatten(0, (-1, BLOCK))[v.long()]
            out.append(b.amax(-1))
    if not out:
        return torch.empty(0, device=scores.device)
    # NaN-safe multiset comparator: NaN sorts as +inf on both sides.
    return torch.sort(torch.nan_to_num(torch.cat(out), nan=float("inf"))).values


def ids_equal_as_sets(a, b):
    return (a.shape == b.shape and int((a < 0).sum()) == int((b < 0).sum())
            and torch.equal(torch.sort(a, dim=1).values,
                            torch.sort(b, dim=1).values))


def selection_values(scores, lens, keep, page):
    masked = scores.clone()
    mask_candidate_scores_(masked, keep, lens, BLOCK)
    out = torch.empty((scores.shape[0], TOPK), dtype=torch.int32, device=dev)
    topk_transform_paged(masked, lens.to(torch.int32), page, out, 64, None)
    vals = torch.gather(masked, 1, out.long().clamp(0, LMAX - 1))
    return torch.sort(torch.where(out >= 0, vals,
                                  torch.full_like(vals, -torch.inf)), 1).values


def timeit(fn, iters=10):
    fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e3


def decode_case(name, rows, lens_list, kind, seed):
    lens = torch.tensor(lens_list, dtype=torch.int64, device=dev)
    scores = make_scores(rows, lens, kind, seed)
    page = torch.arange((LMAX + 63) // 64, dtype=torch.int32, device=dev)
    page = page.unsqueeze(0).expand(rows, -1).contiguous()
    ids_o, keep_o = old_select_candidate_block_mask(scores, lens, TOPK_BLOCKS,
                                                    BLOCK)
    ids_n, keep_n = J.select_candidate_block_mask_jit(scores, lens, TOPK_BLOCKS,
                                                      BLOCK)
    rec = {
        "name": name, "rows": rows, "lens": [int(lens.min()), int(lens.max())],
        "kind": kind,
        "ids_set_equal": bool(ids_equal_as_sets(ids_o, ids_n)),
        "neg1_old": int((ids_o < 0).sum()), "neg1_new": int((ids_n < 0).sum()),
        "kept_value_multiset_equal": bool(torch.equal(
            block_values(scores, ids_o), block_values(scores, ids_n))),
        "keep_equal": bool(keep_o.shape == keep_n.shape
                           and torch.equal(keep_o, keep_n)),
        "keep_count_old": int(keep_o.sum()), "keep_count_new": int(keep_n.sum()),
    }
    so = selection_values(scores, lens, keep_o, page)
    sn = selection_values(scores, lens, keep_n, page)
    rec["selected_score_multiset_equal"] = values_equal(so, sn)
    os.environ["SGLANG_OPT_DSV4_CAND_TOPK_JIT"] = "0"
    ids_off, keep_off = select_candidate_block_mask(
        scores, lens, TOPK_BLOCKS, BLOCK)
    os.environ["SGLANG_OPT_DSV4_CAND_TOPK_JIT"] = "1"
    rec["flag_off_matches_old"] = bool(
        ids_equal_as_sets(ids_off, ids_o) and torch.equal(keep_off, keep_o))
    rec["ms_old"] = round(timeit(lambda: old_select_candidate_block_mask(
        scores, lens, TOPK_BLOCKS, BLOCK), 5), 4)
    rec["ms_new"] = round(timeit(lambda: J.select_candidate_block_mask_jit(
        scores, lens, TOPK_BLOCKS, BLOCK), 5), 4)
    ones = torch.ones_like(lens)
    rec["ms_floor"] = round(timeit(lambda: J.select_candidate_block_mask_jit(
        scores, ones, TOPK_BLOCKS, BLOCK), 5), 4)
    rec["util_pct"] = round(100.0 * rec["ms_floor"] / rec["ms_new"], 1)
    rec["speedup"] = round(rec["ms_old"] / rec["ms_new"], 2)
    del scores, page, ids_o, keep_o, ids_n, keep_n
    torch.cuda.empty_cache()
    return rec


def prefill_case(name, rows, width, lens_list, kind, seed):
    lens = torch.tensor(lens_list, dtype=torch.int64, device=dev)
    g = torch.Generator(device="cpu").manual_seed(seed)
    if kind == "continuous":
        s = torch.randn((rows, width), generator=g)
    else:
        s = torch.randint(0, 8, (rows, width), generator=g).float()
    s = s.to(dev)
    cols = torch.arange(width, device=dev)
    logits = s.masked_fill(cols[None, :] >= lens[:, None], -float("inf"))
    ids_o = old_select_candidate_block_ids(logits, lens[:, None], TOPK_BLOCKS,
                                           BLOCK)
    ids_n = J.select_candidate_block_ids_jit(logits, lens[:, None], TOPK_BLOCKS,
                                             BLOCK)
    rec = {
        "name": name, "rows": rows, "width": width,
        "lens": [int(lens.min()), int(lens.max())], "kind": kind,
        "shape_old": list(ids_o.shape), "shape_new": list(ids_n.shape),
        "ids_set_equal": bool(ids_equal_as_sets(ids_o, ids_n)),
        "neg1_old": int((ids_o < 0).sum()), "neg1_new": int((ids_n < 0).sum()),
        "kept_value_multiset_equal": values_equal(
            block_values(logits, ids_o), block_values(logits, ids_n)),
    }
    os.environ["SGLANG_OPT_DSV4_CAND_TOPK_JIT"] = "0"
    ids_off = select_candidate_block_ids(
        logits, lens[:, None], TOPK_BLOCKS, BLOCK)
    os.environ["SGLANG_OPT_DSV4_CAND_TOPK_JIT"] = "1"
    rec["flag_off_matches_old"] = bool(ids_equal_as_sets(ids_off, ids_o))
    rec["ms_old"] = round(timeit(lambda: old_select_candidate_block_ids(
        logits, lens[:, None], TOPK_BLOCKS, BLOCK), 4), 4)
    rec["ms_new"] = round(timeit(lambda: J.select_candidate_block_ids_jit(
        logits, lens[:, None], TOPK_BLOCKS, BLOCK)), 4)
    ones = torch.ones_like(lens)
    rec["ms_floor"] = round(timeit(lambda: J.select_candidate_block_ids_jit(
        logits, ones[:, None], TOPK_BLOCKS, BLOCK)), 4)
    rec["util_pct"] = round(100.0 * rec["ms_floor"] / rec["ms_new"], 1)
    rec["speedup"] = round(rec["ms_old"] / rec["ms_new"], 2)
    del logits
    torch.cuda.empty_cache()
    return rec


def main():
    out = {"cases": []}
    cases = [
        ("prod_8192_cont", 60, [8192] * 60, "continuous", 11),
        ("prod_8192_quant", 60, [8192] * 60, "quant", 12),
        ("ties_8192", 60, [8192] * 60, "ties", 13),
        ("long_131072", 60, [131072] * 60, "continuous", 14),
        ("mixed_512_16384", 60, [512 + (i % 31) * 512 for i in range(60)],
         "continuous", 15),
        ("zero_len_rows", 8, [0, 1, 7, 8, 9, 511, 512, 513], "continuous", 16),
        ("nan_rows", 8, [8192] * 8, "nan", 17),
        ("rows4_lens8192", 4, [8192] * 4, "continuous", 18),
        ("rows16_lens8192", 16, [8192] * 16, "quant", 19),
        ("long_65536", 60, [65536] * 60, "continuous", 20),
    ]
    for name, rows, lens, kind, seed in cases:
        out["cases"].append(decode_case(name, rows, lens, kind, seed))
        print("decode", out["cases"][-1], flush=True)
    pre = [
        ("prefill_4096", 16, 4096, [3000 + i * 60 for i in range(16)], "continuous", 21),
        ("prefill_8192_ties", 16, 8192, [8000] * 16, "ties", 22),
    ]
    for name, rows, width, lens, kind, seed in pre:
        out["cases"].append(prefill_case(name, rows, width, lens, kind, seed))
        print("prefill", out["cases"][-1], flush=True)
    out["all_pass"] = all(
        bool(c.get("kept_value_multiset_equal"))
        and bool(c.get("selected_score_multiset_equal", True))
        and c["neg1_old"] == c["neg1_new"]
        and c.get("shape_old", c.get("rows")) == c.get("shape_new", c.get("rows"))
        and bool(c.get("flag_off_matches_old", True))
        for c in out["cases"])
    json.dump(out, open("runs/run_dev_stopwindow/check_jit_topk.json", "w"),
              indent=2)
    print(json.dumps({"all_pass": out["all_pass"]}))


if __name__ == "__main__":
    main()
