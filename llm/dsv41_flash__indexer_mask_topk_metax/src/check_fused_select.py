"""Direction B: fused block-maxima + radix select vs the deployed torch path.

Reference: ``candidate_blocks.select_candidate_block_mask`` (deployed, torch
topk over the captured-width maxima).  Candidate: ``fused_select_candidate_block_mask``
(one keys kernel + one chunked radix-select kernel, length-bounded reads).

Acceptance: same -1 underfill count, same picked block-maxima value multiset,
ids sorted-equal where the maxima are tie-free; keep-mask equality reported.
NaN rows are characterized (deployed ``tl.max`` NaN behavior is measured, not
assumed) and the ``nan_slots`` contract is chosen from that evidence.
Timing + roofline util are reported per shape; roofline bytes are the
necessary score bytes (rows x aligned lens x 4B) at 1500 GB/s.
"""
import json
import os
import statistics

os.environ.setdefault("MX_OPT_TOPK_TRANSFORM", "1")

import torch

from sglang.kernels.ops.attention.dsv4.candidate_blocks import (
    _candidate_maxima_kernel,
    select_candidate_block_mask,
)

from src.fused_block_select import fused_select_candidate_block_mask

LMAX = 1_000_448
TOPK_BLOCKS = 2048
BLOCK = 8
BW_GBPS = 1500.0
dev = torch.device("cuda:0")


def make_scores(rows, width, lens_list, kind, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    if kind == "normal":
        s = torch.randn((rows, width), generator=g)
    elif kind == "quant":
        s = torch.randint(-128, 128, (rows, width), generator=g).float()
    elif kind == "nan":
        s = torch.randn((rows, width), generator=g)
        s[:, ::997] = float("nan")
    elif kind == "mixed_nan":
        s = torch.randn((rows, width), generator=g)
        s[0, :1024] = float("nan")
    else:
        raise ValueError(kind)
    s = s.to(dev)
    lens = torch.tensor(lens_list, dtype=torch.int64, device=dev)
    return s, lens


def reference_maxima(scores, lens):
    rows, width = scores.shape
    nblocks = (width + BLOCK - 1) // BLOCK
    maxima = scores.new_empty((rows, nblocks))
    _candidate_maxima_kernel[(rows, (nblocks + 127) // 128)](
        scores, lens, maxima, width, nblocks, scores.stride(0),
        lens.stride(0), BLOCK, 128, num_warps=4)
    return maxima


def picked_values(maxima, ids):
    reach = ids >= 0
    cols = ids.clamp(0, maxima.shape[1] - 1).to(torch.int64)
    vals = torch.gather(maxima, 1, cols)
    vals = torch.where(reach, vals, torch.full_like(vals, -float("inf")))
    return torch.nan_to_num(torch.sort(vals, 1).values, nan=float("inf"))


def compare(maxima, ids_ref, keep_ref, ids_new, keep_new, lens):
    v_ref = picked_values(maxima, ids_ref)
    v_new = picked_values(maxima, ids_new)
    # keep is defined for blocks < ceil(lens/8); the deployed consumer
    # (mask_candidate_scores_) bounds by lens, so the tail is not a contract.
    nb_row = (lens + 7) // 8
    cols = torch.arange(keep_ref.shape[1], device=lens.device)[None, :]
    valid = cols < nb_row[:, None]
    keep_mismatch = int(((keep_ref != keep_new) & valid).sum())
    keep_tail = int(((keep_ref != keep_new) & ~valid).sum())
    return {
        "neg1_ref": int((ids_ref < 0).sum()),
        "neg1_new": int((ids_new < 0).sum()),
        "ids_sorted_equal": bool(torch.equal(torch.sort(ids_ref, 1).values,
                                             torch.sort(ids_new, 1).values)),
        "value_multiset_equal": bool(torch.equal(v_ref, v_new)),
        "keep_equal": keep_mismatch == 0,
        "keep_mismatch": keep_mismatch,
        "keep_tail_diff": keep_tail,
    }


def timeit(fn, iters=10):
    fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def run_case(name, rows, width, lens_list, kind, seed, nan_slots=True):
    scores, lens = make_scores(rows, width, lens_list, kind, seed)
    maxima = reference_maxima(scores, lens)
    ids_ref, keep_ref = select_candidate_block_mask(scores, lens, TOPK_BLOCKS, BLOCK)
    ids_new, keep_new = fused_select_candidate_block_mask(
        scores, lens, TOPK_BLOCKS, BLOCK, nan_slots=nan_slots)
    rec = {
        "name": name, "rows": rows, "width": width,
        "lens": [int(lens.min()), int(lens.max())], "kind": kind,
        "nan_slots": nan_slots,
        **compare(maxima, ids_ref, keep_ref, ids_new, keep_new, lens),
    }
    t_ref = timeit(lambda: select_candidate_block_mask(
        scores, lens, TOPK_BLOCKS, BLOCK))
    t_new = timeit(lambda: fused_select_candidate_block_mask(
        scores, lens, TOPK_BLOCKS, BLOCK, nan_slots=nan_slots))
    lens_max = int(lens.max())
    aligned = ((lens_max + BLOCK - 1) // BLOCK) * BLOCK
    necessary_bytes = rows * aligned * 4
    roofline_ms = necessary_bytes / (BW_GBPS * 1e9) * 1e3
    rec.update({
        "ms_ref": round(t_ref, 4), "ms_new": round(t_new, 4),
        "speedup": round(t_ref / t_new, 2),
        "roofline_ms": round(roofline_ms, 4),
        "util_pct": round(roofline_ms / t_new * 100, 1),
        "deployed_util_pct": round(roofline_ms / t_ref * 100, 1),
    })
    print(rec, flush=True)
    del scores, maxima, ids_ref, keep_ref, ids_new, keep_new
    torch.cuda.empty_cache()
    return rec


def main():
    cases = []
    # Production captured width (1,000,448) at the decode shapes.
    for lens in (8192, 16376, 32768, 65536, 131072):
        cases.append(run_case(f"fused_60x_lmax_lens{lens}", 60, LMAX,
                              [lens] * 60, "normal", 100 + lens // 1000))
    # Smaller batches.
    for rows in (4, 16):
        cases.append(run_case(f"fused_{rows}x_lmax_lens8192", rows, LMAX,
                              [8192] * rows, "normal", 200 + rows))
    # Mixed lengths within the batch.
    cases.append(run_case("fused_16x_lmax_mixed", 16, LMAX,
                          [512, 1000, 2048, 8192, 16376, 32768, 65536,
                           131072] * 2, "normal", 301))
    # Tie-heavy int8-like maxima.
    cases.append(run_case("fused_16x_lmax_quant_lens8192", 16, LMAX,
                          [8192] * 16, "quant", 302))
    # Underfill (k > finite blocks) and zero-length rows.
    cases.append(run_case("fused_8x_lmax_lens100", 8, LMAX, [100] * 8,
                          "normal", 303))
    cases.append(run_case("fused_4x_lmax_zero_len", 4, LMAX,
                          [0, 7, 64, 8192], "normal", 304))
    # Boundary ties with nb > k (selection must stay a valid top-k by value).
    cases.append(run_case("fused_60x_lmax_quant_lens65536", 60, LMAX,
                          [65536] * 60, "quant", 307))
    cases.append(run_case("fused_60x_lmax_quant_lens131072", 60, LMAX,
                          [131072] * 60, "quant", 308))
    # NaN characterization: deployed behavior vs both contracts.
    nan_a = run_case("fused_nan_8x_lmax_lens8192_slots", 8, LMAX,
                     [8192] * 8, "nan", 305, nan_slots=True)
    nan_b = run_case("fused_nan_8x_lmax_lens8192_drop", 8, LMAX,
                     [8192] * 8, "nan", 305, nan_slots=False)
    nan_c = run_case("fused_mixed_nan_8x_lmax", 8, LMAX, [8192] * 8,
                     "mixed_nan", 306, nan_slots=True)
    out = {"cases": cases, "nan_characterization": {
        "slots": nan_a, "drop": nan_b, "mixed_slots": nan_c}}
    ok = all(c["neg1_ref"] == c["neg1_new"] and c["value_multiset_equal"]
             for c in cases)
    out["all_pass_values"] = ok
    json.dump(out, open("runs/run_dev_stopwindow/check_fused_select.json", "w"),
              indent=2, default=str)
    print(json.dumps({"all_pass_values": ok}))
    for c in cases:
        print(c["name"], "ids_eq", c["ids_sorted_equal"],
              "keep_eq", c["keep_equal"], "neg1", c["neg1_ref"],
              c["neg1_new"], "speedup", c["speedup"], "util", c["util_pct"])


if __name__ == "__main__":
    main()
