"""Per-step attribution of the CAND_TOPK_JIT replacement.

Gate 0 trace: each verify step runs the publish chain once - one block-maxima
kernel, one torch block top-k, one publish top-k - i.e. exactly one
``select_candidate_block_mask`` + one ``topk_transform_paged``.  This harness
runs that pair for N steps at the production shape under flag 0 and flag 1,
counts which path each call took via ``_CAND_TOPK_STATS`` and reports per-step
wall time (sync per step).  The consume selection (``topk_among_blocks``) is
measured separately; it is not on the 0.5.22 decode trace path and its counter
stays 0 in the decode loop, which the harness verifies.
"""
import json
import os
import statistics
import time

import torch

from sglang.kernels.ops.attention.dsv4 import candidate_blocks as CB
from sglang.kernels.ops.attention.dsv4.candidate_blocks import (
    select_candidate_block_mask,
    topk_among_blocks,
)
from sglang.kernels.ops.attention.dsv4.topk import topk_transform_paged

LMAX = 1_000_448
TOPK_BLOCKS = 2048
BLOCK = 8
TOPK = 512
STEPS = 20
dev = torch.device("cuda:0")


def build(rows, lens_value, seed=7):
    g = torch.Generator(device="cpu").manual_seed(seed)
    scores = torch.randn((rows, LMAX), generator=g).to(dev)
    lens = torch.full((rows,), lens_value, dtype=torch.int64, device=dev)
    cols = torch.arange(LMAX, device=dev)
    scores = scores.masked_fill(cols[None, :] >= lens[:, None], -float("inf"))
    page = torch.arange((LMAX + 63) // 64, dtype=torch.int32, device=dev)
    page = page.unsqueeze(0).expand(rows, -1).contiguous()
    out = torch.empty((rows, TOPK), dtype=torch.int32, device=dev)
    return scores, lens, lens.to(torch.int32), page, out


def run_publish_steps(flag, steps=STEPS):
    os.environ["SGLANG_OPT_DSV4_CAND_TOPK_JIT"] = flag
    scores, lens, lens32, page, out = build(60, 8192)
    fn = lambda: (
        select_candidate_block_mask(scores, lens, TOPK_BLOCKS, BLOCK),
        topk_transform_paged(scores, lens32, page, out, 64, None),
    )
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    CB._CAND_TOPK_STATS.update(
        {k: 0 for k in CB._CAND_TOPK_STATS})
    samples = []
    for _ in range(steps):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - t0) * 1e3)
    stats = dict(CB._CAND_TOPK_STATS)
    del scores
    torch.cuda.empty_cache()
    return {
        "flag": flag, "steps": steps,
        "median_ms_per_step": statistics.median(samples),
        "mean_ms_per_step": statistics.mean(samples),
        "min_ms": min(samples), "max_ms": max(samples),
        "counters": stats,
        "counters_per_step": {k: v / steps for k, v in stats.items()},
        "samples_ms": [round(s, 4) for s in samples],
    }


def run_consume_steps(flag, steps=10):
    os.environ["SGLANG_OPT_DSV4_CAND_TOPK_JIT"] = flag
    scores, lens, lens32, page, out = build(60, 8192)
    blocks, _ = select_candidate_block_mask(scores, lens, TOPK_BLOCKS, BLOCK)
    fn = lambda: topk_among_blocks(scores, lens, blocks, TOPK, BLOCK)
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(steps):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - t0) * 1e3)
    del scores
    torch.cuda.empty_cache()
    return {"flag": flag, "median_ms_per_step": statistics.median(samples),
            "steps": steps}


def main():
    out = {
        "note": ("per-step cost of the publish call site pair; Gate 0 trace "
                 "counts one select_candidate_block_mask per verify step"),
        "publish_flag0": run_publish_steps("0"),
        "publish_flag1": run_publish_steps("1"),
        "consume_flag0": run_consume_steps("0"),
        "consume_flag1": run_consume_steps("1"),
    }
    a = out["publish_flag0"]["median_ms_per_step"]
    b = out["publish_flag1"]["median_ms_per_step"]
    out["publish_delta_ms_per_step"] = a - b
    out["publish_speedup"] = a / b
    json.dump(out, open("runs/run_dev_stopwindow/step_counters.json", "w"),
              indent=2)
    print(json.dumps({k: out[k] for k in
                      ("publish_delta_ms_per_step", "publish_speedup")}))
    for k in ("publish_flag0", "publish_flag1"):
        v = out[k]
        print(k, round(v["median_ms_per_step"], 4), "ms/step", v["counters"],
              "per-step", v["counters_per_step"])
    for k in ("consume_flag0", "consume_flag1"):
        print(k, round(out[k]["median_ms_per_step"], 4), "ms/step")


if __name__ == "__main__":
    main()
