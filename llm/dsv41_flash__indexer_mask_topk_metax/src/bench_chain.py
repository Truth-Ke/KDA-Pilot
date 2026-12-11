#!/usr/bin/env python3
"""In-process stop-window harness: deployed chain pieces vs candidates.

Runs on the C550 host in the announced stop window (GPU4, taskset 144-159),
same process, same tensors, ABBA windows. Produces:

  --mode check : exact mask equivalence, block-selection equivalence and the
                 selected-score-multiset equivalence on production shapes.
  --mode bench : wall-clock ABBA per-call times for the mask arm, the block
                 selection arm and the native top-k, plus A/A noise.

The deployed arm is the deployed Triton/mcoplib code imported from the task's
PYTHONPATH (/root/metax_sglang/python); the candidate arm is src/candidate.py.
No number from this file is written into docs/ except via its JSON output.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

import torch
import triton
import triton.language as tl

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sglang.kernels.ops.attention.dsv4.candidate_blocks import (  # noqa: E402
    mask_candidate_scores_,
    select_candidate_block_mask,
)
from sglang.kernels.ops.attention.dsv4.topk import topk_transform_paged  # noqa: E402

import src.candidate as C  # noqa: E402
import src.mask_cuda as MC  # noqa: E402

TOPK = 512
TOPK_BLOCKS = 2048
BLOCK = 8
LMAX = 1_000_448  # production captured ratio-1 compressed width (trace grid 977*1024)

# Measured-achievable C500/C550 reference bandwidths (user directive; prefer
# measured over the 1600-1800 GB/s spec): read-only 1558 GB/s, d2d one-way
# 679 GB/s (1358 GB/s read+write). Compute peaks: 280 TFLOPS bf16 / 560 TOPS
# int8, reported for the compute-bound classification only.
BW_READ_GBS = 1558.0
BW_WRITE_GBS = 679.0
BW_RW_GBS = 1358.0
PEAK_BF16_TFLOPS = 280.0


@triton.jit
def _noop_kernel(OUT):
    """Minimal real launch with the same grid: one store per program."""
    tl.store(OUT + tl.program_id(0) * 2048 + tl.program_id(1), 1.0)


@triton.jit
def _noop1d_kernel(OUT):
    tl.store(OUT + tl.program_id(0), 1.0)


def _floor_ms_1d(n, warps, iters):
    scratch = torch.empty(n, dtype=torch.float32, device="cuda")
    fn = lambda: _noop1d_kernel[(n,)](scratch, num_warps=warps)
    fn()
    torch.cuda.synchronize()
    return _time(fn, iters)


def _floor_ms(rows, splits, warps, iters):
    scratch = torch.empty(rows * 2048, dtype=torch.float32, device="cuda")
    fn = lambda: _noop_kernel[(rows, splits)](scratch, num_warps=warps)
    fn()
    torch.cuda.synchronize()
    return _time(fn, iters)


def _lens_block_masked(lens, keep):
    """active columns, active blocks, and masked (written) columns for the
    benchmark's keep pattern; CPU tensors, vectorized per row."""
    lens_cpu = lens.cpu().to(torch.int64)
    keep_cpu = keep.cpu()
    active = int(lens_cpu.sum())
    nb_sum = 0
    masked = 0
    for r in range(lens_cpu.numel()):
        nb = int((lens_cpu[r] + BLOCK - 1) // BLOCK)
        nb_sum += nb
        if nb == 0:
            continue
        b = torch.arange(nb)
        width_b = torch.clamp(lens_cpu[r] - b * BLOCK, max=BLOCK)
        kept = keep_cpu[r, :nb]
        masked += int(width_b[~kept].sum())
    return active, nb_sum, masked


def lens_for(rows: int, lc: int, device):
    """Ragged lens around `lc`: newest request at lc, others 1..lc."""
    base = torch.linspace(max(1, lc // 2), lc, rows, device=device)
    return base.to(torch.int64).clamp(min=1, max=lc)


def make_scores(rows: int, width: int, kind: str, device, seed: int = 0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    if kind == "continuous":
        s = torch.randn(rows, width, generator=g)
    elif kind == "quantized":
        s = (torch.randn(rows, width, generator=g) * 8).round() * 0.125
    elif kind == "heavy_ties":
        s = (torch.randn(rows, width, generator=g) * 2).round()
    else:
        raise ValueError(kind)
    return s.to(device)


def zero_pad_mask(scores, lens, block_size=8):
    """Set columns >= lens to -inf (production score rows are only valid below
    lens; the deployed kernels never read past it, so this matches serving)."""
    width = scores.shape[1]
    cols = torch.arange(width, device=scores.device)
    return scores.masked_fill(cols[None, :] >= lens[:, None], -float("inf"))


def selection_ref(scores, lens, keep, page_table):
    """Deployed native top-k on masked scores -> selected score multiset."""
    rows, width = scores.shape
    masked = scores.clone()
    mask_candidate_scores_(masked, keep, lens, BLOCK)
    out = torch.empty((rows, TOPK), dtype=torch.int32, device=scores.device)
    topk_transform_paged(masked, lens.to(torch.int32), page_table, out, 64, None)
    vals = torch.gather(masked, 1, out.long().clamp(0, width - 1))
    vals = torch.where(out >= 0, vals, torch.full_like(vals, -torch.inf))
    return out, vals


def blocks_equiv(scores, lens, keep_a, keep_b):
    """Keep-set equality; on mismatch compare the kept block-max value multisets
    (ties may reorder block ids)."""
    if keep_a.shape == keep_b.shape and torch.equal(keep_a, keep_b):
        return {"keep_equal": True, "value_multiset_equal": True}
    nb = min(keep_a.shape[1], keep_b.shape[1])
    a = scores[:, : nb * BLOCK].unflatten(1, (nb, BLOCK)).amax(-1)
    va = torch.sort(a.masked_select(keep_a[:, :nb])).values
    vb = torch.sort(a.masked_select(keep_b[:, :nb])).values
    eq = va.numel() == vb.numel() and torch.equal(va, vb)
    return {"keep_equal": False, "value_multiset_equal": bool(eq),
            "kept_a": int(keep_a.sum()), "kept_b": int(keep_b.sum())}


def run_check(args):
    dev = torch.device("cuda:0")
    torch.cuda.init()
    prop = torch.cuda.get_device_properties(0)
    out = {
        "device": str(dev),
        "name": prop.name,
        "pci_bus_id": str(getattr(prop, "pci_bus_id", "")),
        "cases": [],
    }
    # production-honest shapes: rows = verify rows (bs x 4), width = 1M captured
    cases = [
        ("rows60_lens8192_cont", 60, 8192, "continuous"),
        ("rows60_lens8192_quant", 60, 8192, "quantized"),
        ("rows60_lens8192_ties", 60, 8192, "heavy_ties"),
        ("rows4_lens8192_ties", 4, 8192, "heavy_ties"),
        ("rows60_lens512_quant", 60, 512, "quantized"),     # identity path
        ("rows60_lens16376_ties", 60, 16376, "heavy_ties"),  # nblocks == 2047
        ("rows60_lens16384_ties", 60, 16384, "heavy_ties"),  # nblocks == 2048
        ("rows8_lens131072_quant", 8, 131072, "quantized"),  # real top-k path
    ]
    for name, rows, lc, kind in cases:
        lens = lens_for(rows, lc, dev)
        raw = make_scores(rows, LMAX, kind, dev, seed=abs(hash(name)) % 10000)
        # production: columns past lens are not read by any consumer; set -inf
        cols = torch.arange(LMAX, device=dev)
        raw = raw.masked_fill(cols[None, :] >= lens[:, None], -float("inf"))
        rec = {"name": name, "rows": rows, "lens": [int(lens.min()), int(lens.max())],
               "kind": kind}
        # --- mask arm equivalence (exact bit pattern on the masked buffer) ---
        # Production-reachable keep: the deployed source's own selection. When
        # ceil(lens/8) <= topk_blocks every block is kept (coverage guard).
        blocks, keep = select_candidate_block_mask(raw, lens, TOPK_BLOCKS, BLOCK)
        a = raw.clone()
        b = raw.clone()
        c = raw.clone()
        d = raw.clone()
        e = raw.clone()
        mask_candidate_scores_(a, keep, lens, BLOCK)
        C.mask_scores_candidate(b, keep, lens, BLOCK)
        C.mask_scores_shift(c, keep, lens, BLOCK)
        MC.mask_scores_cuda(d, keep, lens, BLOCK, 8, TOPK_BLOCKS, "half")
        MC.mask_scores_cuda(e, keep, lens, BLOCK, 8, TOPK_BLOCKS, "block")
        rec["mask_exact"] = bool(torch.equal(a, b))
        rec["mask_shift_exact"] = bool(torch.equal(a, c))
        rec["mask_cuda_half_exact"] = bool(torch.equal(a, d))
        rec["mask_cuda_block_exact"] = bool(torch.equal(a, e))
        rec["mask_nonfinite_a"] = int(torch.isinf(a).sum())
        # --- block selection (deployed vs candidate) ---
        # identity page table at the deployed index page size (64 slots)
        page = torch.arange((LMAX + 63) // 64, dtype=torch.int32, device=dev)
        page = page.unsqueeze(0).expand(rows, -1).contiguous()
        ids_a, keep_a = select_candidate_block_mask(raw, lens, TOPK_BLOCKS, BLOCK)
        ids_b, keep_b = C.select_blocks_candidate(raw, lens, TOPK_BLOCKS, BLOCK, LMAX)
        rec["select"] = blocks_equiv(raw, lens, keep_a, keep_b)
        rec["ids_a_minus1"] = int((ids_a < 0).sum())
        rec["ids_b_minus1"] = int((ids_b < 0).sum())
        # --- selected-score multiset with each arm's keep ---
        out_a, vals_a = selection_ref(raw, lens, keep_a, page)
        out_b, vals_b = selection_ref(raw, lens, keep_b, page)
        sa = torch.sort(vals_a, dim=1).values
        sb = torch.sort(vals_b, dim=1).values
        rec["score_multiset_equal"] = bool(torch.equal(sa, sb))
        # fused mask+topk: same kept candidate multiset, no masked buffer
        out_f = torch.full((rows, TOPK), -1, dtype=torch.int32, device=dev)
        C.fused_mask_topk(raw, ids_a, lens, page, out_f, BLOCK, 64)
        reach = out_f >= 0
        cols_f = out_f.clamp(0, LMAX - 1).to(torch.int64)
        vals_f = torch.gather(raw, 1, cols_f)
        vals_f = torch.where(reach, vals_f, torch.full_like(vals_f, -torch.inf))
        sf = torch.sort(vals_f, dim=1).values
        rec["fused_score_multiset_equal"] = bool(torch.equal(sa, sf))
        rec["fused_page_neg1"] = int((out_f < 0).sum())
        rec["deployed_page_neg1"] = int((out_a < 0).sum())
        rec["picks"] = int(out_a.shape[1])
        out["cases"].append(rec)
        del raw, a, b, c, d, e, ids_a, keep_a, ids_b, keep_b, out_a, out_b
        del vals_a, vals_b, out_f, vals_f
        torch.cuda.empty_cache()
    out["all_pass"] = all(c["mask_exact"] and c["mask_shift_exact"]
                          and c["mask_cuda_half_exact"]
                          and c["mask_cuda_block_exact"]
                          and c["select"]["value_multiset_equal"]
                          and c["score_multiset_equal"]
                          and c["fused_score_multiset_equal"] for c in out["cases"])
    json.dump(out, open(args.out, "w"), indent=2)
    print(json.dumps({k: out[k] for k in ("all_pass",)}, indent=0))
    for c in out["cases"]:
        print(c["name"], "mask", c["mask_exact"], "shift", c["mask_shift_exact"],
              "cuda", c["mask_cuda_half_exact"], c["mask_cuda_block_exact"],
              "keep", c["select"], "scores", c["score_multiset_equal"],
              "fused", c["fused_score_multiset_equal"],
              "neg1", c["deployed_page_neg1"], c["fused_page_neg1"])
    return 0 if out["all_pass"] else 1


def _time(fn, iters):
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e3  # ms/call


def run_bench(args):
    dev = torch.device("cuda:0")
    torch.cuda.init()
    prop = torch.cuda.get_device_properties(0)
    rows = args.rows
    lc = args.lens
    lens = lens_for(rows, lc, dev)
    raw = make_scores(rows, LMAX, args.kind, dev, seed=1)
    cols = torch.arange(LMAX, device=dev)
    raw = raw.masked_fill(cols[None, :] >= lens[:, None], -float("inf"))
    # Production-reachable keep from the deployed selection (coverage guard:
    # ceil(lens/8) <= topk_blocks => every block kept, the mask is a no-op).
    blocks, keep = select_candidate_block_mask(raw, lens, TOPK_BLOCKS, BLOCK)
    page = torch.arange((LMAX + 63) // 64, dtype=torch.int32, device=dev)
    page = page.unsqueeze(0).expand(rows, -1).contiguous()
    out = torch.empty((rows, TOPK), dtype=torch.int32, device=dev)

    # warm up both arms (also JIT-compiles the candidate Triton kernels)
    for _ in range(3):
        mask_candidate_scores_(raw, keep, lens, BLOCK)
        C.mask_scores_candidate(raw, keep, lens, BLOCK)
        select_candidate_block_mask(raw, lens, TOPK_BLOCKS, BLOCK)
        C.select_blocks_candidate(raw, lens, TOPK_BLOCKS, BLOCK, LMAX)
        topk_transform_paged(raw, lens.to(torch.int32), page, out, 64, None)
    torch.cuda.synchronize()

    arms = {
        "mask_deployed": lambda: mask_candidate_scores_(raw, keep, lens, BLOCK),
        "mask_c_s1_t1024_w4": lambda: C.mask_scores_candidate(
            raw, keep, lens, BLOCK, 1024, 4, 1),
        "mask_c_s2_t1024_w4": lambda: C.mask_scores_candidate(
            raw, keep, lens, BLOCK, 1024, 4, 2),
        "mask_c_s4_t512_w4": lambda: C.mask_scores_candidate(
            raw, keep, lens, BLOCK, 512, 4, 4),
        "mask_c_s8_t512_w8": lambda: C.mask_scores_candidate(
            raw, keep, lens, BLOCK, 512, 8, 8),
        "mask_c_s4_t2048_w8": lambda: C.mask_scores_candidate(
            raw, keep, lens, BLOCK, 2048, 8, 4),
        "mask_c_s8_t2048_w8": lambda: C.mask_scores_candidate(
            raw, keep, lens, BLOCK, 2048, 8, 8),
        "mask_c_s4_t4096_w8": lambda: C.mask_scores_candidate(
            raw, keep, lens, BLOCK, 4096, 8, 4),
        "mask_c_s16_t1024_w4": lambda: C.mask_scores_candidate(
            raw, keep, lens, BLOCK, 1024, 4, 16),
        "mask_c_s32_t1024_w4": lambda: C.mask_scores_candidate(
            raw, keep, lens, BLOCK, 1024, 4, 32),
        "mask_b_s8_t256_w8": lambda: C.mask_scores_blocks(
            raw, keep, lens, BLOCK, 256, 8, 8),
        "mask_b_s4_t512_w8": lambda: C.mask_scores_blocks(
            raw, keep, lens, BLOCK, 512, 8, 4),
        "mask_b_s2_t1024_w8": lambda: C.mask_scores_blocks(
            raw, keep, lens, BLOCK, 1024, 8, 2),
        "mask_b_s8_t512_w4": lambda: C.mask_scores_blocks(
            raw, keep, lens, BLOCK, 512, 4, 8),
        "mask_t_4096_w8": lambda: C.mask_scores_tiles(
            raw, keep, lens, BLOCK, 4096, LMAX, 8),
        "mask_t_8192_w8": lambda: C.mask_scores_tiles(
            raw, keep, lens, BLOCK, 8192, LMAX, 8),
        "mask_a_s8_t256_w8": lambda: C.mask_scores_blocks_aligned(
            raw, keep, lens, BLOCK, 256, 8, 8),
        "mask_a_s4_t512_w8": lambda: C.mask_scores_blocks_aligned(
            raw, keep, lens, BLOCK, 512, 8, 4),
        "mask_a_s8_t512_w8": lambda: C.mask_scores_blocks_aligned(
            raw, keep, lens, BLOCK, 512, 8, 8),
        "mask_a_s4_t1024_w8": lambda: C.mask_scores_blocks_aligned(
            raw, keep, lens, BLOCK, 1024, 8, 4),
        "mask_sh_s8_t256_w8": lambda: C.mask_scores_shift(
            raw, keep, lens, BLOCK, 256, 8, 8),
        "mask_sh_s8_t512_w8": lambda: C.mask_scores_shift(
            raw, keep, lens, BLOCK, 512, 8, 8),
        "mask_sh_s8_t1024_w8": lambda: C.mask_scores_shift(
            raw, keep, lens, BLOCK, 1024, 8, 8),
        "mask_sh_s8_t2048_w8": lambda: C.mask_scores_shift(
            raw, keep, lens, BLOCK, 2048, 8, 8),
        "mask_x_half_s4": lambda: MC.mask_scores_cuda(
            raw, keep, lens, BLOCK, 4, TOPK_BLOCKS, "half"),
        "mask_x_half_s8": lambda: MC.mask_scores_cuda(
            raw, keep, lens, BLOCK, 8, TOPK_BLOCKS, "half"),
        "mask_x_half_s16": lambda: MC.mask_scores_cuda(
            raw, keep, lens, BLOCK, 16, TOPK_BLOCKS, "half"),
        "mask_x_block_s8": lambda: MC.mask_scores_cuda(
            raw, keep, lens, BLOCK, 8, TOPK_BLOCKS, "block"),
        "probe_x_diag0": lambda: MC.mask_scores_cuda(
            probe_buf, keep, lens, BLOCK, 8, TOPK_BLOCKS, "diag", 0),
        "probe_x_diag1": lambda: MC.mask_scores_cuda(
            probe_buf, keep, lens, BLOCK, 8, TOPK_BLOCKS, "diag", 1),
        "probe_x_diag2": lambda: MC.mask_scores_cuda(
            probe_buf, keep, lens, BLOCK, 8, TOPK_BLOCKS, "diag", 2),
        "probe_x_diag3": lambda: MC.mask_scores_cuda(
            probe_buf, keep, lens, BLOCK, 8, TOPK_BLOCKS, "diag", 3),
        "probe_x_diag4": lambda: MC.mask_scores_cuda(
            probe_buf, keep, lens, BLOCK, 8, TOPK_BLOCKS, "diag", 4),
        "probe_x_diag5": lambda: MC.mask_scores_cuda(
            probe_buf, keep, lens, BLOCK, 8, TOPK_BLOCKS, "diag", 5),
        "probe_x_diag6": lambda: MC.mask_scores_cuda(
            probe_buf, keep, lens, BLOCK, 8, TOPK_BLOCKS, "diag", 6),
        "probe_x_diag7_s8": lambda: MC.mask_scores_cuda(
            probe_buf, keep, lens, BLOCK, 8, TOPK_BLOCKS, "diag", 7),
        "probe_x_diag7_s16": lambda: MC.mask_scores_cuda(
            probe_buf, keep, lens, BLOCK, 16, TOPK_BLOCKS, "diag", 7),
        "probe_x_diag7_s32": lambda: MC.mask_scores_cuda(
            probe_buf, keep, lens, BLOCK, 32, TOPK_BLOCKS, "diag", 7),
        "select_deployed": lambda: select_candidate_block_mask(raw, lens, TOPK_BLOCKS, BLOCK),
        "select_c_s1_t256_w8": lambda: C.select_blocks_candidate(
            raw, lens, TOPK_BLOCKS, BLOCK, LMAX, None, 256, 8, 1),
        "select_c_s4_t128_w4": lambda: C.select_blocks_candidate(
            raw, lens, TOPK_BLOCKS, BLOCK, LMAX, None, 128, 4, 4),
        "select_c_s8_t128_w4": lambda: C.select_blocks_candidate(
            raw, lens, TOPK_BLOCKS, BLOCK, LMAX, None, 128, 4, 8),
        "native_topk": lambda: topk_transform_paged(raw, lens.to(torch.int32), page, out, 64, None),
        "probe_fill_4096_w8": lambda: C.probe_store(probe_buf, lens, 4096, False, 8),
        "probe_fill_1024_w4": lambda: C.probe_store(probe_buf, lens, 1024, False, 4),
        "probe_fill_4096_mask": lambda: C.probe_store(probe_buf, lens, 4096, True, 8),
        "probe_block_512_w8": lambda: C.probe_block_store(
            probe_buf, keep, lens, BLOCK, 512, 8),
        "probe_block_256_w8": lambda: C.probe_block_store(
            probe_buf, keep, lens, BLOCK, 256, 8),
        "probe_torch_fill": lambda: probe_buf.fill_(-float("inf")),
        "probe_torch_copy": lambda: probe_buf2.copy_(probe_buf),
        "fused_op": lambda: C.fused_mask_topk(
            raw, blocks, lens, page, fused_out, BLOCK, 64),
    }
    probe_buf = torch.empty((rows, lc), dtype=torch.float32, device=dev)
    probe_buf2 = torch.empty_like(probe_buf)
    fused_out = torch.empty((rows, TOPK), dtype=torch.int32, device=dev)
    nb_cap = (LMAX + BLOCK - 1) // BLOCK
    active, nb_sum, masked = _lens_block_masked(lens, keep)

    # --- measured launch floors (minimal real launch, same grids) ---
    floors_mask = {
        "s1_w4": _floor_ms(rows, 1, 4, args.iters),
        "s2_w4": _floor_ms(rows, 2, 4, args.iters),
        "s4_w4": _floor_ms(rows, 4, 4, args.iters),
        "s4_w8": _floor_ms(rows, 4, 8, args.iters),
        "s16_w4": _floor_ms(rows, 16, 4, args.iters),
        "s32_w4": _floor_ms(rows, 32, 4, args.iters),
        "s2_w8": _floor_ms(rows, 2, 8, args.iters),
        "s8_w4": _floor_ms(rows, 8, 4, args.iters),
        "s8_w8": _floor_ms(rows, 8, 8, args.iters),
    }
    floor_deployed_mask = _floor_ms(rows, (LMAX + 1023) // 1024, 4, args.iters)
    ones_i64 = torch.ones(rows, dtype=torch.int64, device=dev)
    floor_cuda = {}
    for tag, splits in (("s4", 4), ("s8", 8), ("s16", 16)):
        fn = lambda: MC.mask_scores_cuda(
            raw, keep, ones_i64, BLOCK, splits, TOPK_BLOCKS, "half")
        fn()
        torch.cuda.synchronize()
        floor_cuda[tag] = _time(fn, args.iters)
    blocks_min = torch.full_like(blocks, -1)
    blocks_min[:, 0] = 0
    fused_floor = _time(
        lambda: C.fused_mask_topk(raw, blocks_min, ones_i64, page, fused_out,
                                  BLOCK, 64), args.iters)
    sel_floor = {}
    for tag, tile, warps, splits in (("s1", 256, 8, 1), ("s4", 128, 4, 4),
                                     ("s8", 128, 4, 8)):
        fn = lambda: C.select_blocks_candidate(
            raw, ones_i64, TOPK_BLOCKS, BLOCK, LMAX, None, tile, warps, splits)
        fn()
        torch.cuda.synchronize()
        sel_floor[tag] = _time(fn, args.iters)
    ones_i32 = torch.ones(rows, dtype=torch.int32, device=dev)
    floor_topk = _time(
        lambda: topk_transform_paged(raw, ones_i32, page, out, 64, None), args.iters)
    tiles_4096 = (LMAX + 4096 - 1) // 4096
    floor_t4096 = _floor_ms_1d(rows * tiles_4096, 8, args.iters)
    tiles_8192 = (LMAX + 8192 - 1) // 8192
    floor_t8192 = _floor_ms_1d(rows * tiles_8192, 8, args.iters)
    dep_sel_fn = lambda: select_candidate_block_mask(raw, ones_i64, TOPK_BLOCKS, BLOCK)
    dep_sel_fn()
    torch.cuda.synchronize()
    dep_sel_floor = _time(dep_sel_fn, args.iters)

    def roof_ms(R, W, flops):
        t_mem = max(R / (BW_READ_GBS * 1e6), W / (BW_WRITE_GBS * 1e6),
                    (R + W) / (BW_RW_GBS * 1e6))
        t_comp = flops / (PEAK_BF16_TFLOPS * 1e9)
        return t_mem, t_comp, max(t_mem, t_comp)

    mask_rw = (active * 1.0, masked * 4.0, 2.0 * active)
    kept_bytes = (active - masked) * 4.0
    cap_bytes = float(rows * blocks.shape[1] * BLOCK * 4)
    fused_rw = (kept_bytes + cap_bytes, 2.0 * cap_bytes, 0.0)
    maxd_rw = (active * 4.0, rows * nb_cap * 4.0, 7.0 * nb_sum)
    maxc_rw = (active * 4.0, nb_sum * 4.0, 7.0 * nb_sum)
    dep_rw = (maxd_rw[0] + rows * nb_cap * 4.0 + rows * TOPK_BLOCKS * 4.0,
              maxd_rw[1] + rows * TOPK_BLOCKS * 4.0 + rows * nb_cap * 1.0
              + rows * TOPK_BLOCKS * 4.0,
              maxd_rw[2] + 8.0 * nb_sum)
    can_rw = (maxc_rw[0] + 2 * nb_sum * 4.0 + rows * 1024 * 4.0
              + rows * 2048 * 4.0,
              maxc_rw[1] + 2 * rows * 1024 * 4.0 + rows * 1024 * 4.0
              + rows * nb_cap * 1.0 + rows * 2048 * 4.0,
              maxc_rw[2] + 8.0 * nb_sum)
    nk_rw = ((active + rows * TOPK) * 4.0, active * 4.0, 0.0)

    res = {"device": str(dev), "name": prop.name,
           "pci_bus_id": str(getattr(prop, "pci_bus_id", "")),
           "rows": rows, "lens": [int(lens.min()), int(lens.max())], "kind": args.kind,
           "iters": args.iters, "groups": args.groups, "arms": {},
           "roofline": {
               "model": {
                   "bw_read_gbs": BW_READ_GBS, "bw_write_gbs": BW_WRITE_GBS,
                   "bw_rw_gbs": BW_RW_GBS, "peak_bf16_tflops": PEAK_BF16_TFLOPS,
                   "note": "prefer measured-achievable BW; launch floor decides "
                           "the regime when the traffic floor is below it",
               },
               "shape": {"rows": rows, "lens_min": int(lens.min()),
                         "lens_max": int(lens.max()), "width": LMAX,
                         "nblocks_cap": nb_cap, "active_cols": active,
                         "active_blocks": nb_sum, "masked_cols": masked},
               "floors_ms": {"mask_grids": floors_mask,
                             "deployed_mask_grid": floor_deployed_mask,
                             "select_pipeline": sel_floor,
                             "native_topk": floor_topk},
               "arms": {},
               "variants": {},
           }}
    samples = {k: [] for k in arms}
    for g in range(args.groups):
        order = list(arms)
        if g % 2:
            order = order[::-1]
        for name in order:
            samples[name].append(_time(arms[name], args.iters))
    for name, ss in samples.items():
        res["arms"][name] = {
            "median_ms": statistics.median(ss), "min_ms": min(ss),
            "max_ms": max(ss), "samples_ms": ss,
        }

    for name in arms:
        if name.startswith("probe_"):
            m = res["arms"][name]["median_ms"]
            if "copy" in name:
                byt = 2.0 * active * 4.0
            elif "block" in name:
                byt = masked * 4.0
            else:
                byt = active * 4.0
            print(f"{name:28s} median {m:.4f} ms  "
                  f"effective {byt / (m * 1e6):7.1f} GB/s "
                  f"(bytes {byt / 1e6:.1f} MB)")

    def speedup(a, b):
        return res["arms"][a]["median_ms"] / res["arms"][b]["median_ms"]

    def aa(a):
        return 100 * abs(samples[a][0] - samples[a][-1]) / samples[a][0]

    arm_roof = {
        "mask_deployed": (mask_rw, floor_deployed_mask),
        "mask_c_s1_t1024_w4": (mask_rw, floors_mask["s1_w4"]),
        "mask_c_s2_t1024_w4": (mask_rw, floors_mask["s2_w4"]),
        "mask_c_s4_t512_w4": (mask_rw, floors_mask["s4_w4"]),
        "mask_c_s8_t512_w8": (mask_rw, floors_mask["s8_w8"]),
        "mask_c_s4_t2048_w8": (mask_rw, floors_mask["s4_w8"]),
        "mask_c_s8_t2048_w8": (mask_rw, floors_mask["s8_w8"]),
        "mask_c_s4_t4096_w8": (mask_rw, floors_mask["s4_w8"]),
        "mask_c_s16_t1024_w4": (mask_rw, floors_mask["s16_w4"]),
        "mask_c_s32_t1024_w4": (mask_rw, floors_mask["s32_w4"]),
        "mask_b_s8_t256_w8": (mask_rw, floors_mask["s8_w8"]),
        "mask_b_s4_t512_w8": (mask_rw, floors_mask["s4_w8"]),
        "mask_b_s2_t1024_w8": (mask_rw, floors_mask["s2_w8"]),
        "mask_b_s8_t512_w4": (mask_rw, floors_mask["s8_w4"]),
        "mask_t_4096_w8": (mask_rw, floor_t4096),
        "mask_t_8192_w8": (mask_rw, floor_t8192),
        "mask_a_s8_t256_w8": (mask_rw, floors_mask["s8_w8"]),
        "mask_a_s4_t512_w8": (mask_rw, floors_mask["s4_w8"]),
        "mask_a_s8_t512_w8": (mask_rw, floors_mask["s8_w8"]),
        "mask_a_s4_t1024_w8": (mask_rw, floors_mask["s4_w8"]),
        "mask_sh_s8_t256_w8": (mask_rw, floors_mask["s8_w8"]),
        "mask_sh_s8_t512_w8": (mask_rw, floors_mask["s8_w8"]),
        "mask_sh_s8_t1024_w8": (mask_rw, floors_mask["s8_w8"]),
        "mask_sh_s8_t2048_w8": (mask_rw, floors_mask["s8_w8"]),
        "mask_x_half_s4": (mask_rw, floor_cuda["s4"]),
        "mask_x_half_s8": (mask_rw, floor_cuda["s8"]),
        "mask_x_half_s16": (mask_rw, floor_cuda["s16"]),
        "mask_x_block_s8": (mask_rw, floor_cuda["s8"]),
        "select_deployed": (dep_rw, dep_sel_floor),
        "select_c_s1_t256_w8": (can_rw, sel_floor["s1"]),
        "select_c_s4_t128_w4": (can_rw, sel_floor["s4"]),
        "select_c_s8_t128_w4": (can_rw, sel_floor["s8"]),
        "native_topk": (nk_rw, floor_topk),
        "fused_op": (fused_rw, fused_floor),
    }
    deployed_of = {"mask_deployed": None, "select_deployed": None,
                   "native_topk": None,
                   "fused_op": ("mask_deployed", "native_topk")}
    for m in ("mask_c_s1_t1024_w4", "mask_c_s2_t1024_w4",
              "mask_c_s4_t512_w4", "mask_c_s8_t512_w8",
              "mask_c_s4_t2048_w8", "mask_c_s8_t2048_w8",
              "mask_c_s4_t4096_w8", "mask_c_s16_t1024_w4",
              "mask_c_s32_t1024_w4", "mask_b_s8_t256_w8",
              "mask_b_s4_t512_w8", "mask_b_s2_t1024_w8",
              "mask_b_s8_t512_w4", "mask_t_4096_w8", "mask_t_8192_w8",
              "mask_a_s8_t256_w8", "mask_a_s4_t512_w8",
              "mask_a_s8_t512_w8", "mask_a_s4_t1024_w8",
              "mask_sh_s8_t256_w8", "mask_sh_s8_t512_w8",
              "mask_sh_s8_t1024_w8", "mask_sh_s8_t2048_w8",
              "mask_x_half_s4", "mask_x_half_s8", "mask_x_half_s16",
              "mask_x_block_s8"):
        deployed_of[m] = "mask_deployed"
    for s in ("select_c_s1_t256_w8", "select_c_s4_t128_w4",
              "select_c_s8_t128_w4"):
        deployed_of[s] = "select_deployed"
    for name, (rw, floor) in arm_roof.items():
        t_mem, t_comp, t_roof = roof_ms(*rw)
        meas = res["arms"][name]["median_ms"]
        rec = {"traffic_ms": t_mem, "compute_ms": t_comp, "roofline_ms": t_roof,
               "measured_ms": meas,
               "ideal_bytes": rw[0] + rw[1], "flops": rw[2]}
        if floor is not None:
            rec["launch_floor_ms"] = floor
        # Binding acceptance: >=70% of the regime-appropriate reference
        # (traffic roofline, compute peak, or measured launch floor), target
        # >=85%; 70-85% only acceptable with a >=5% win on serving shapes.
        if t_comp > 2 * t_mem:
            rec["regime"] = "compute-bound"
            util = 100.0 * t_comp / meas
            rec["regime_reference"] = "compute"
        elif floor is not None and t_roof < floor:
            rec["regime"] = "launch/latency-bound"
            util = 100.0 * floor / meas
            rec["regime_reference"] = "launch_floor"
            rec["measured_over_floor"] = meas / floor
        else:
            rec["regime"] = "bandwidth-bound"
            util = 100.0 * t_roof / meas
            rec["regime_reference"] = "traffic"
        rec["utilization_pct"] = util
        dep = deployed_of.get(name)
        if dep:
            if isinstance(dep, tuple):
                dep_ms = sum(res["arms"][d]["median_ms"] for d in dep)
            else:
                dep_ms = res["arms"][dep]["median_ms"]
            rec["speedup_vs_deployed"] = dep_ms / meas
            rec["meets_70"] = util >= 70.0
            rec["target_85"] = util >= 85.0
            rec["beats_deployed_5pct"] = rec["speedup_vs_deployed"] >= 1.05
            rec["accepted"] = (util >= 85.0) or (
                util >= 70.0 and rec["beats_deployed_5pct"])
        res["roofline"]["arms"][name] = rec

    md = res["arms"]["mask_deployed"]["median_ms"]
    sd = res["arms"]["select_deployed"]["median_ms"]
    nk = res["arms"]["native_topk"]["median_ms"]
    res["step_deployed_ms"] = 4 * md + sd + 5 * nk
    dep_step_rw = (4 * mask_rw[0] + dep_rw[0] + 5 * nk_rw[0],
                   4 * mask_rw[1] + dep_rw[1] + 5 * nk_rw[1],
                   4 * mask_rw[2] + dep_rw[2])
    t_mem, t_comp, t_roof = roof_ms(*dep_step_rw)
    dep_step_floor = 4 * floor_deployed_mask + dep_sel_floor + 5 * floor_topk
    dep_launch = t_roof < dep_step_floor
    res["roofline"]["step_deployed"] = {
        "traffic_ms": t_mem, "compute_ms": t_comp, "roofline_ms": t_roof,
        "measured_ms": res["step_deployed_ms"],
        "regime": "launch/latency-bound" if dep_launch else "bandwidth-bound",
        "regime_reference": "launch_floor" if dep_launch else "traffic",
        "launch_floor_ms": dep_step_floor,
        "utilization_pct": 100.0 * (
            dep_step_floor if dep_launch else t_roof) / res["step_deployed_ms"],
    }
    variants = {
        # tag: (mask arm, select arm, mask-floor key, select-floor key)
        "cv1_s1": ("mask_c_s1_t1024_w4", "select_c_s1_t256_w8", "s1_w4", "s1"),
        "cv2_s2": ("mask_c_s2_t1024_w4", "select_c_s4_t128_w4", "s2_w4", "s4"),
        "cv3_s4": ("mask_c_s4_t512_w4", "select_c_s8_t128_w4", "s4_w4", "s8"),
        "cv4_s8": ("mask_c_s8_t512_w8", "select_c_s8_t128_w4", "s8_w8", "s8"),
        "cv5_t2048": ("mask_c_s4_t2048_w8", "select_c_s8_t128_w4", "s4_w8", "s8"),
        "cv6_t4096": ("mask_c_s4_t4096_w8", "select_c_s8_t128_w4", "s4_w8", "s8"),
        "cv7_s16": ("mask_c_s16_t1024_w4", "select_c_s8_t128_w4", "s16_w4", "s8"),
        "cv8_s32": ("mask_c_s32_t1024_w4", "select_c_s8_t128_w4", "s32_w4", "s8"),
        "cv9_b256": ("mask_b_s8_t256_w8", "select_c_s8_t128_w4", "s8_w8", "s8"),
        "cv10_b512": ("mask_b_s4_t512_w8", "select_c_s8_t128_w4", "s4_w8", "s8"),
        "cv11_b1024": ("mask_b_s2_t1024_w8", "select_c_s8_t128_w4", "s2_w8", "s8"),
        "cv12_bw4": ("mask_b_s8_t512_w4", "select_c_s8_t128_w4", "s8_w4", "s8"),
        "cv13_t4096": ("mask_t_4096_w8", "select_c_s8_t128_w4", "s8_w8", "s8"),
        "cv14_t8192": ("mask_t_8192_w8", "select_c_s8_t128_w4", "s8_w8", "s8"),
        "cv15_a256": ("mask_a_s8_t256_w8", "select_c_s8_t128_w4", "s8_w8", "s8"),
        "cv16_a512s4": ("mask_a_s4_t512_w8", "select_c_s8_t128_w4", "s4_w8", "s8"),
        "cv17_a512s8": ("mask_a_s8_t512_w8", "select_c_s8_t128_w4", "s8_w8", "s8"),
        "cv18_a1024": ("mask_a_s4_t1024_w8", "select_c_s8_t128_w4", "s4_w8", "s8"),
        "cv19_sh256": ("mask_sh_s8_t256_w8", "select_c_s8_t128_w4", "s8_w8", "s8"),
        "cv20_sh512": ("mask_sh_s8_t512_w8", "select_c_s8_t128_w4", "s8_w8", "s8"),
        "cv21_sh1024": ("mask_sh_s8_t1024_w8", "select_c_s8_t128_w4", "s8_w8", "s8"),
        "cv22_sh2048": ("mask_sh_s8_t2048_w8", "select_c_s8_t128_w4", "s8_w8", "s8"),
        "cv23_x_s4": ("mask_x_half_s4", "select_c_s8_t128_w4", "s8_w8", "s8"),
        "cv24_x_s8": ("mask_x_half_s8", "select_c_s8_t128_w4", "s8_w8", "s8"),
        "cv25_x_s16": ("mask_x_half_s16", "select_c_s8_t128_w4", "s8_w8", "s8"),
        "cv26_x_block": ("mask_x_block_s8", "select_c_s8_t128_w4", "s8_w8", "s8"),
        "cv27_fused": ("fused_op", "select_c_s8_t128_w4", "s8_w8", "s8"),
    }
    res["variants"] = {}
    for tag, (m, s, mf, sf) in variants.items():
        mc = res["arms"][m]["median_ms"]
        sc = res["arms"][s]["median_ms"]
        if tag == "cv27_fused":
            # 4 fused consumers replace 4 (mask + native topk) pairs; the
            # publish-side native top-k remains.
            step_meas = 4 * mc + sc + 1 * nk
            step_rw = (4 * fused_rw[0] + can_rw[0] + nk_rw[0],
                       4 * fused_rw[1] + can_rw[1] + nk_rw[1],
                       4 * fused_rw[2] + can_rw[2])
            t_mem, t_comp, t_roof = roof_ms(*step_rw)
            step_floor = 4 * fused_floor + sel_floor[sf] + floor_topk
        else:
            step_meas = 4 * mc + sc + 5 * nk
            step_rw = (4 * mask_rw[0] + can_rw[0] + 5 * nk_rw[0],
                       4 * mask_rw[1] + can_rw[1] + 5 * nk_rw[1],
                       4 * mask_rw[2] + can_rw[2])
            t_mem, t_comp, t_roof = roof_ms(*step_rw)
            step_floor = 4 * floors_mask[mf] + sel_floor[sf] + 5 * floor_topk
        rec = {
            "mask_arm": m, "select_arm": s,
            "mask_speedup": ((res["arms"]["mask_deployed"]["median_ms"] + nk) / mc)
                            if tag == "cv27_fused" else speedup("mask_deployed", m),
            "mask_aa_pct": aa(m),
            "select_speedup": speedup("select_deployed", s),
            "select_aa_pct": aa(s),
            "step_candidate_ms": step_meas,
        }
        rec["step_speedup"] = res["step_deployed_ms"] / step_meas
        rec["step_roofline_ms"] = t_roof
        rec["step_launch_floor_ms"] = step_floor
        if t_comp > 2 * t_mem:
            rec["step_regime"] = "compute-bound"
            step_util = 100.0 * t_comp / step_meas
            ref = "compute"
        elif t_roof < step_floor:
            rec["step_regime"] = "launch/latency-bound"
            step_util = 100.0 * step_floor / step_meas
            rec["step_measured_over_floor"] = step_meas / step_floor
            ref = "launch_floor"
        else:
            rec["step_regime"] = "bandwidth-bound"
            step_util = 100.0 * t_roof / step_meas
            ref = "traffic"
            rec["step_measured_over_floor"] = step_meas / step_floor
        rec["step_utilization_pct"] = step_util
        rec["step_meets_70"] = step_util >= 70.0
        rec["step_target_85"] = step_util >= 85.0
        # Operator-level acceptance (binding rule): each replaced deployed
        # kernel must reach util>=85%, or util>=70% with a >=1.05x
        # kernel-vs-kernel speedup at the same shapes. E2E is Gate 3, not this.
        m_roof = res["roofline"]["arms"][m]
        s_roof = res["roofline"]["arms"][s]
        rec["operator_acceptance"] = {
            "mask": {k: m_roof.get(k) for k in
                     ("utilization_pct", "regime", "speedup_vs_deployed",
                      "meets_70", "target_85", "accepted")},
            "select": {k: s_roof.get(k) for k in
                       ("utilization_pct", "regime", "speedup_vs_deployed",
                        "meets_70", "target_85", "accepted")},
            "all_operators_accepted": bool(m_roof.get("accepted")
                                           and s_roof.get("accepted")),
        }
        rec["step_accepted"] = rec["operator_acceptance"]["all_operators_accepted"]
        rec["step_speedup_vs_deployed_context"] = rec["step_speedup"]
        res["variants"][tag] = rec
        res["roofline"]["variants"][tag] = {
            "traffic_ms": t_mem, "compute_ms": t_comp, "roofline_ms": t_roof,
            "launch_floor_ms": step_floor, "measured_ms": step_meas,
            "regime": rec["step_regime"], "regime_reference": ref,
            "utilization_pct": step_util,
            "meets_70": rec["step_meets_70"],
            "target_85": rec["step_target_85"],
            "operator_acceptance": rec["operator_acceptance"],
            "accepted": rec["step_accepted"],
        }
    json.dump(res, open(args.out, "w"), indent=2)
    for name, rec in res["arms"].items():
        print(f"{name:22s} median {rec['median_ms']:.4f} ms")
    print(f"step_deployed {res['step_deployed_ms']:.4f} ms")
    for tag, v in res["variants"].items():
        print(f"{tag}: mask {v['mask_speedup']:.3f}x (AA {v['mask_aa_pct']:.2f}%) "
              f"select {v['select_speedup']:.3f}x (AA {v['select_aa_pct']:.2f}%) "
              f"step {v['step_speedup']:.3f}x -> {v['step_candidate_ms']:.4f} ms "
              f"[{v['step_regime']} util {v['step_utilization_pct']:.1f}% "
              f"op_accept mask={v['operator_acceptance']['mask']['accepted']} "
              f"select={v['operator_acceptance']['select']['accepted']} "
              f"accepted={v['step_accepted']}]")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("check", "bench"), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", type=int, default=60)
    ap.add_argument("--lens", type=int, default=8192)
    ap.add_argument("--kind", default="quantized")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--groups", type=int, default=7)
    args = ap.parse_args()
    return run_check(args) if args.mode == "check" else run_bench(args)


if __name__ == "__main__":
    sys.exit(main())
