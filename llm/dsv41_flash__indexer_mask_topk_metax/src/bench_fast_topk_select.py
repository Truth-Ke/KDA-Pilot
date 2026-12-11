"""fast_topk (mcoplib, fixed k=2048) as the decode block-selection top-k.

Compares three chains for `select_candidate_block_mask` at decode shapes:
  T  deployed torch: _candidate_maxima_kernel + maxima.topk + keep scatter
  J  our JIT chain (flag SGLANG_OPT_DSV4_CAND_TOPK_JIT=1): amax8 + v2 + scatter
  F  minima kernel + torch.ops.sgl_kernel.fast_topk + keep scatter

Also re-measures topk_transform v1 (AOT) vs v2 (JIT) with the unit_test
bandwidth formula bytes = bs*(2*seq + k)*4 (test_sgl_topk_transform_512.py).
All timings are CUDA-graph replay (10 reps/graph), the production regime.
"""
import json
import os

import torch
import triton
import triton.language as tl

import mcoplib.sgl_kernel  # noqa: F401  registers torch.ops.sgl_kernel

from sglang.kernels.ops.attention.dsv4.candidate_blocks import (
    _candidate_maxima_kernel,
    _keep_from_ids_kernel,
    amax8_varlen,
    select_candidate_block_mask,
)
from sglang.kernels.ops.attention.dsv4.topk import (
    plan_topk_v2,
    topk_transform_paged_v2,
)

@triton.jit
def _keep_zero_words_kernel(KEEP32, LENS, NB4, BLK: tl.constexpr):
    """Length-bounded keep zeroing with int32-word stores (4 blocks/word)."""
    row = tl.program_id(0)
    w = tl.program_id(1) * BLK + tl.arange(0, BLK)
    length = tl.load(LENS + row)
    nb_row = (length + 7) // 8
    tl.store(KEEP32 + row * NB4 + w, 0, (w < NB4) & (w * 4 < nb_row))


LMAX = 1_000_448
TOPK_BLOCKS = 2048
BLOCK = 8
PAGE = 64
dev = torch.device("cuda:0")
RESULTS = []


def set_cand_flag(on):
    os.environ["SGLANG_OPT_DSV4_CAND_TOPK_JIT"] = "1" if on else "0"


def build(rows, width, lens_list, seed, kind="normal"):
    g = torch.Generator(device="cpu").manual_seed(seed)
    if kind == "quant":
        scores = torch.randint(-128, 128, (rows, width), generator=g).float()
    elif kind == "nan":
        scores = torch.randn((rows, width), generator=g)
        scores[:, ::997] = float("nan")
    else:
        scores = torch.randn((rows, width), generator=g)
    scores = scores.to(dev)
    lens = torch.tensor(lens_list, dtype=torch.int64, device=dev)
    cols = torch.arange(width, device=dev)
    # Mirrors the deployed dense decode: only columns < lens are meaningful.
    scores = scores.masked_fill(cols[None, :] >= lens[:, None], -float("inf"))
    return scores, lens


def maxima_of(scores, lens):
    rows, width = scores.shape
    nblocks = (width + BLOCK - 1) // BLOCK
    maxima = scores.new_empty((rows, nblocks))
    _candidate_maxima_kernel[(rows, (nblocks + 127) // 128)](
        scores, lens, maxima, width, nblocks, scores.stride(0),
        lens.stride(0), BLOCK, 128, num_warps=4)
    return maxima, nblocks


def chain_fast_topk(scores, lens):
    rows, width = scores.shape
    maxima, nblocks = maxima_of(scores, lens)
    k = min(TOPK_BLOCKS, nblocks)
    ids = torch.empty((rows, k), dtype=torch.int32, device=scores.device)
    nb_row = ((lens + BLOCK - 1) // BLOCK).to(torch.int32)
    torch.ops.sgl_kernel.fast_topk(maxima, ids, nb_row, None)
    keep = torch.zeros((rows, nblocks), dtype=torch.bool, device=scores.device)
    if rows:
        _keep_from_ids_kernel[(rows,)](
            ids, keep, k, nblocks, triton.next_power_of_2(k), num_warps=4)
    return ids, keep


def chain_amax_fast(scores, lens, keep_mode):
    rows, width = scores.shape
    nblocks = (width + BLOCK - 1) // BLOCK
    k = min(TOPK_BLOCKS, nblocks)
    lens32 = lens.reshape(-1).to(torch.int32)
    nb_row = ((lens + BLOCK - 1) // BLOCK).to(torch.int32)
    keys = amax8_varlen(scores, lens32)
    ids = torch.empty((rows, k), dtype=torch.int32, device=scores.device)
    torch.ops.sgl_kernel.fast_topk(keys, ids, nb_row, None)
    if keep_mode == "torch":
        keep = torch.zeros((rows, nblocks), dtype=torch.bool,
                           device=scores.device)
    else:
        keep = torch.empty((rows, nblocks), dtype=torch.bool,
                           device=scores.device)
        keep32 = keep.view(torch.int32)
        _keep_zero_words_kernel[(rows, triton.cdiv(nblocks // 4, 1024))](
            keep32, lens32, nblocks // 4, 1024, num_warps=4)
    if rows:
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
    return vals[len(vals) // 2] / reps  # ms/call


def picked_values(maxima, ids):
    reach = ids >= 0
    cols = ids.clamp(min=0).to(torch.int64)
    v = torch.gather(maxima, 1, cols)
    v = torch.where(reach, v, torch.full_like(v, -float("inf")))
    return torch.nan_to_num(torch.sort(v, 1).values, nan=float("inf"))


def compare(maxima, ids_t, keep_t, ids_f, keep_f):
    return {
        "ids_sorted_equal": bool(torch.equal(torch.sort(ids_t, 1).values,
                                             torch.sort(ids_f, 1).values)),
        "value_multiset_equal": bool(torch.equal(picked_values(maxima, ids_t),
                                                 picked_values(maxima, ids_f))),
        "neg1_torch": int((ids_t < 0).sum()),
        "neg1_fast": int((ids_f < 0).sum()),
        "keep_equal": bool(torch.equal(keep_t, keep_f)),
        "keep_mismatch": int((keep_t != keep_f).sum()),
    }


def run_case(name, rows, width, lens_list, seed, kind="normal"):
    scores, lens = build(rows, width, lens_list, seed, kind)
    maxima, nblocks = maxima_of(scores, lens)
    set_cand_flag(False)
    ids_t, keep_t = select_candidate_block_mask(scores, lens, TOPK_BLOCKS, BLOCK)
    t_t = time_graph(lambda: select_candidate_block_mask(
        scores, lens, TOPK_BLOCKS, BLOCK))
    set_cand_flag(True)
    ids_j, keep_j = select_candidate_block_mask(scores, lens, TOPK_BLOCKS, BLOCK)
    t_j = time_graph(lambda: select_candidate_block_mask(
        scores, lens, TOPK_BLOCKS, BLOCK))
    set_cand_flag(False)
    ids_f, keep_f = chain_fast_topk(scores, lens)
    t_f = time_graph(lambda: chain_fast_topk(scores, lens))
    # component timings
    nb_row = ((lens + BLOCK - 1) // BLOCK).to(torch.int32)
    k = min(TOPK_BLOCKS, nblocks)
    ids_buf = torch.empty((rows, k), dtype=torch.int32, device=dev)

    def fast_topk_only():
        torch.ops.sgl_kernel.fast_topk(maxima, ids_buf, nb_row, None)

    t_ft = time_graph(fast_topk_only)
    t_max = time_graph(lambda: maxima_of(scores, lens))
    ids_h, keep_h = chain_amax_fast(scores, lens, "torch")
    rec_h = compare(maxima, ids_t, keep_t, ids_h, keep_h)
    t_h = time_graph(lambda: chain_amax_fast(scores, lens, "torch"))
    ids_h2, keep_h2 = chain_amax_fast(scores, lens, "words")
    rec_h2 = compare(maxima, ids_t, keep_t, ids_h2, keep_h2)
    t_h2 = time_graph(lambda: chain_amax_fast(scores, lens, "words"))
    lens_aligned = ((int(lens.max()) + BLOCK - 1) // BLOCK) * BLOCK
    necessary_bytes = rows * lens_aligned * 4
    rec = {
        "name": name, "rows": rows, "width": width, "kind": kind,
        "lens": [int(lens.min()), int(lens.max())],
        **compare(maxima, ids_t, keep_t, ids_f, keep_f),
        "ids_jit_vs_torch_sorted_equal": bool(torch.equal(
            torch.sort(ids_t, 1).values, torch.sort(ids_j, 1).values)),
        "ms_torch": round(t_t, 4), "ms_jit": round(t_j, 4),
        "ms_fast_topk_chain": round(t_f, 4),
        "ms_fast_topk_kernel": round(t_ft, 4),
        "ms_maxima_kernel": round(t_max, 4),
        "ms_amax_fast_chain_torchkeep": round(t_h, 4),
        "ms_amax_fast_chain_wordkeep": round(t_h2, 4),
        "amax_fast_ids_sorted_equal": rec_h["ids_sorted_equal"],
        "amax_fast_value_multiset_equal": rec_h["value_multiset_equal"],
        "amax_fast_keep_equal": rec_h["keep_equal"],
        "amax_fast_word_ids_sorted_equal": rec_h2["ids_sorted_equal"],
        "amax_fast_word_value_multiset_equal": rec_h2["value_multiset_equal"],
        "amax_fast_word_keep_mismatch": rec_h2["keep_mismatch"],
        "speedup_fast_vs_torch": round(t_t / t_f, 2),
        "speedup_fast_vs_jit": round(t_j / t_f, 2),
        "speedup_amax_fast_vs_torch": round(t_t / t_h, 2),
        "speedup_amax_fast_word_vs_torch": round(t_t / t_h2, 2),
        "speedup_amax_fast_word_vs_jit": round(t_j / t_h2, 2),
        "necessary_gbs_fast_chain": round(
            necessary_bytes / (t_f * 1e6), 1) if t_f else None,
    }
    print(rec, flush=True)
    del scores, maxima, ids_t, keep_t, ids_j, keep_j, ids_f, keep_f
    torch.cuda.empty_cache()
    return rec


def topk_bandwidth_recheck():
    """v1 (AOT) vs v2 (JIT) with the unit_test bandwidth formula."""
    out = []
    for bs, seq in ((60, 8192), (60, 16376), (60, 66551), (132, 66551)):
        g = torch.Generator(device="cpu").manual_seed(7000 + seq)
        width = (seq + 7) // 8 * 8  # 32-byte row alignment for v2
        scores = torch.randn((bs, width), generator=g).to(dev)
        lens = torch.full((bs,), seq, dtype=torch.int32, device=dev)
        pages = (width + 16 - 1) // 16
        page_table = torch.arange(pages, dtype=torch.int32, device=dev)
        page_table = page_table.unsqueeze(0).expand(bs, -1).contiguous()
        out1 = torch.empty((bs, 512), dtype=torch.int32, device=dev)
        out2 = torch.empty((bs, 512), dtype=torch.int32, device=dev)
        plan = plan_topk_v2(lens)

        def run_v1():
            torch.ops.sgl_kernel.topk_transform_v1.default(
                scores, lens, out1, page_table, 16, None)

        def run_v2():
            topk_transform_paged_v2(scores, lens, page_table, out2, 16, plan,
                                    None)

        def bench(fn, iters=50):
            for _ in range(5):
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

        ms1 = bench(run_v1)
        ms2 = bench(run_v2)
        g1 = time_graph(run_v1)
        g2 = time_graph(run_v2)
        bytes_ = bs * (2 * seq + 512) * 4
        rec = {
            "bs": bs, "seq": seq, "k": 512, "page_size": 16,
            "v1_ms_eager": round(ms1, 4), "v2_ms_eager": round(ms2, 4),
            "v1_ms_graph": round(g1, 4), "v2_ms_graph": round(g2, 4),
            "v1_gbs_eager": round(bytes_ / (ms1 * 1e6), 1),
            "v2_gbs_eager": round(bytes_ / (ms2 * 1e6), 1),
            "v1_gbs_graph": round(bytes_ / (g1 * 1e6), 1),
            "v2_gbs_graph": round(bytes_ / (g2 * 1e6), 1),
            "speedup_eager": round(ms1 / ms2, 2),
            "speedup_graph": round(g1 / g2, 2),
            "v1_branch": "hist4096" if seq <= 16384 else "radix2pass",
        }
        print(rec, flush=True)
        out.append(rec)
        del scores
        torch.cuda.empty_cache()
    return out


def main():
    out = {"chains": [], "topk_bandwidth": None}
    cases = (
        ("fast_60_lmax_lens8192", 60, LMAX, [8192] * 60, 41),
        ("fast_60_lmax_lens16376", 60, LMAX, [16376] * 60, 42),
        ("fast_60_lmax_lens65536", 60, LMAX, [65536] * 60, 43),
        ("fast_60_lmax_lens131072", 60, LMAX, [131072] * 60, 44),
        ("fast_16_lmax_lens8192", 16, LMAX, [8192] * 16, 45),
        ("fast_16_lmax_mixed", 16, LMAX,
         [512, 2048, 8192, 16376, 32768, 65536, 131072, 2048] * 2, 46),
        ("fast_60_lmax_quant_lens16376", 60, LMAX, [16376] * 60, 47, "quant"),
        ("fast_60_lmax_quant_lens131072", 60, LMAX, [131072] * 60, 48, "quant"),
        ("fast_8_lmax_nan_lens8192", 8, LMAX, [8192] * 8, 49, "nan"),
    )
    for case in cases:
        name, rows, width, lens_list, seed = case[:5]
        kind = case[5] if len(case) > 5 else "normal"
        out["chains"].append(run_case(name, rows, width, lens_list, seed, kind))
    out["topk_bandwidth"] = topk_bandwidth_recheck()
    json.dump(out, open("runs/run_dev_stopwindow/fast_topk_select.json", "w"),
              indent=2, default=str)
    print("DONE")


if __name__ == "__main__":
    main()
