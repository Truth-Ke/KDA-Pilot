"""Check the 1-kernel 5->1 fused block selection vs the deployed torch path.

Reuses the reference/compare machinery of ``check_fused_select.py`` but calls
``fused_select_candidate_block_mask_1k`` (one kernel, no scratch buffer).
Also records memory behavior (the S1 lesson): allocation/reserved deltas over
a repeat loop, so a leak or a new large allocation per call is visible before
anything goes near the service.
"""
import json
import os

os.environ.setdefault("MX_OPT_TOPK_TRANSFORM", "1")

import torch

from sglang.kernels.ops.attention.dsv4.candidate_blocks import (
    select_candidate_block_mask,
)

from src.fused_select_1k import fused_select_candidate_block_mask_1k
from src.check_fused_select import (
    BLOCK, LMAX, TOPK_BLOCKS, compare, make_scores, picked_values,
    reference_maxima, timeit,
)

OUT = "runs/run_dev_stopwindow/check_fused_select_1k.json"


def mem_snapshot():
    return {
        "allocated_mb": round(torch.cuda.memory_allocated() / 2**20, 2),
        "reserved_mb": round(torch.cuda.memory_reserved() / 2**20, 2),
        "max_allocated_mb": round(torch.cuda.max_memory_allocated() / 2**20, 2),
    }


def mem_growth(fn, iters=20):
    fn()
    torch.cuda.synchronize()
    before = mem_snapshot()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    after = mem_snapshot()
    return {
        "iters": iters,
        "before": before,
        "after": after,
        "alloc_delta_mb": round(
            after["allocated_mb"] - before["allocated_mb"], 2),
        "reserved_delta_mb": round(
            after["reserved_mb"] - before["reserved_mb"], 2),
    }


def run_case(name, rows, width, lens_list, kind, seed, nan_slots=True):
    scores, lens = make_scores(rows, width, lens_list, kind, seed)
    maxima = reference_maxima(scores, lens)
    ids_ref, keep_ref = select_candidate_block_mask(
        scores, lens, TOPK_BLOCKS, BLOCK)
    ids_new, keep_new = fused_select_candidate_block_mask_1k(
        scores, lens, TOPK_BLOCKS, BLOCK, nan_slots=nan_slots)
    rec = {
        "name": name, "rows": rows, "width": width,
        "lens": [int(lens.min()), int(lens.max())], "kind": kind,
        "nan_slots": nan_slots,
        **compare(maxima, ids_ref, keep_ref, ids_new, keep_new, lens),
    }
    fn = lambda: fused_select_candidate_block_mask_1k(
        scores, lens, TOPK_BLOCKS, BLOCK, nan_slots=nan_slots)
    t_new = timeit(fn)
    t_ref = timeit(lambda: select_candidate_block_mask(
        scores, lens, TOPK_BLOCKS, BLOCK))
    rec["ms_new"] = round(t_new, 4)
    rec["ms_ref"] = round(t_ref, 4)
    rec["speedup"] = round(t_ref / t_new, 2)
    rec["memory"] = mem_growth(fn)
    print(rec, flush=True)
    del scores, maxima, ids_ref, keep_ref, ids_new, keep_new
    torch.cuda.empty_cache()
    return rec


def main():
    cases = []
    # Small shapes first: the S1 lesson says validate memory behavior before
    # anything large or service-adjacent.
    cases.append(run_case("fused1k_1x_lens512", 1, LMAX, [512], "normal", 1))
    cases.append(run_case("fused1k_4x_lens8192", 4, LMAX, [8192] * 4,
                          "normal", 2))
    cases.append(run_case("fused1k_16x_lens8192", 16, LMAX, [8192] * 16,
                          "normal", 3))
    # Production shape.
    for lens in (8192, 16376, 32768, 65536, 131072):
        cases.append(run_case(f"fused1k_60x_lens{lens}", 60, LMAX,
                              [lens] * 60, "normal", 100 + lens // 1000))
    # Mixed lens, underfill, zero-length, ties.
    cases.append(run_case("fused1k_16x_mixed", 16, LMAX,
                          [512, 1000, 2048, 8192, 16376, 32768, 65536,
                           131072] * 2, "normal", 301))
    cases.append(run_case("fused1k_8x_lens100", 8, LMAX, [100] * 8,
                          "normal", 303))
    cases.append(run_case("fused1k_4x_zero_len", 4, LMAX,
                          [0, 7, 64, 8192], "normal", 304))
    cases.append(run_case("fused1k_60x_quant_lens65536", 60, LMAX,
                          [65536] * 60, "quant", 307))
    cases.append(run_case("fused1k_60x_quant_lens131072", 60, LMAX,
                          [131072] * 60, "quant", 308))
    # NaN characterization.
    nan_a = run_case("fused1k_nan_8x_slots", 8, LMAX, [8192] * 8, "nan",
                     305, nan_slots=True)
    nan_b = run_case("fused1k_nan_8x_drop", 8, LMAX, [8192] * 8, "nan",
                     305, nan_slots=False)
    nan_c = run_case("fused1k_mixed_nan_8x", 8, LMAX, [8192] * 8,
                     "mixed_nan", 306)
    out = {"cases": cases, "nan_characterization": {
        "slots": nan_a, "drop": nan_b, "mixed_slots": nan_c}}
    ok = all(c["neg1_ref"] == c["neg1_new"] and c["value_multiset_equal"]
             and c["keep_equal"] for c in cases)
    out["all_pass_values"] = ok
    out["max_alloc_delta_mb"] = max(
        abs(c["memory"]["alloc_delta_mb"]) for c in cases)
    out["max_reserved_delta_mb"] = max(
        abs(c["memory"]["reserved_delta_mb"]) for c in cases)
    json.dump(out, open(OUT, "w"), indent=2, default=str)
    print(json.dumps({
        "all_pass_values": ok,
        "max_alloc_delta_mb": out["max_alloc_delta_mb"],
        "max_reserved_delta_mb": out["max_reserved_delta_mb"],
    }))


if __name__ == "__main__":
    main()
