"""CUDA-graph per-step measurement of the v1 -> v2 decode token top-k swap.

The production decode runs inside a captured CUDA graph, so eager wall-clock
(used for the correctness harness) overstates the cost.  Here each call is
captured once and replayed: 5 calls per replay mirror the 5 v1 calls/step the
Gate 0 trace attributes to this kernel.  The same pipeline at lens=1 is the
measured launch floor for the regime (60-row decode, k=512), and the traffic
roofline is reported for reference.

Shapes: production rows=60, lens 8192/16376/65536/131072, at width=lens and at
the captured lmax=1,000,448 row stride (reads are length-bounded, so the two
should agree if the kernel does not scan the captured width).
"""
import json
import os
import statistics

os.environ.setdefault("MX_OPT_TOPK_TRANSFORM", "1")

import torch

from types import SimpleNamespace

from sglang.srt.layers.attention.dsv4.v41_indexer.dense_blocks import (
    _TOKEN_TOPK_STATS,
    _token_topk_transform,
)

LMAX = 1_000_448
PAGE = 64
TOPK = 512
CALLS_PER_STEP = 5
dev = torch.device("cuda:0")


def build(rows, width, lens_value):
    g = torch.Generator(device="cpu").manual_seed(1000 + lens_value)
    scores = torch.randn((rows, width), generator=g).to(dev)
    lens = torch.full((rows,), lens_value, dtype=torch.int32, device=dev)
    pages = (width + PAGE - 1) // PAGE
    page = torch.arange(pages, dtype=torch.int32, device=dev)
    page = page.unsqueeze(0).expand(rows, -1).contiguous()
    out = torch.empty((rows, TOPK), dtype=torch.int32, device=dev)
    return scores, lens, page, out


def capture(fn, warmups=3):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(warmups):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    torch.cuda.synchronize()
    return graph


def replay_ms(graph, iters=20):
    samples = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end))
    return statistics.median(samples), min(samples)


def measure(flag, rows, width, lens_value, calls=CALLS_PER_STEP):
    os.environ["SGLANG_OPT_DSV4_TOKEN_TOPK_V2"] = flag
    scores, lens, page, out = build(rows, width, lens_value)
    meta = SimpleNamespace(page_table=page, compressed_page_size=PAGE)
    raw = torch.empty_like(out)

    def fn():
        for _ in range(calls):
            _token_topk_transform(scores, lens, meta, out, raw)

    _TOKEN_TOPK_STATS["v1"] = 0
    _TOKEN_TOPK_STATS["v2"] = 0
    graph = capture(fn)
    counters = dict(_TOKEN_TOPK_STATS)  # Python ran during capture
    med, best = replay_ms(graph)
    rec = {
        "flag": "v1" if flag == "0" else "v2",
        "rows": rows, "width": width, "lens": lens_value, "calls": calls,
        "captured_path_calls": counters,
        "median_ms_per_step": round(med, 4),
        "min_ms_per_step": round(best, 4),
        "us_per_call": round(med * 1e3 / calls, 2),
    }
    del graph, scores, out, raw
    torch.cuda.empty_cache()
    return rec


def main():
    out = {"note": ("CUDA-graph replay, 5 calls/replay (the Gate 0 trace's "
                    "v1 calls/step count)"), "shapes": []}
    # Measured launch floor: the same captured pipeline at lens=1, same grid.
    floor = {"lens": 1, "width": LMAX}
    for flag in ("0", "1"):
        floor["v1" if flag == "0" else "v2"] = measure(flag, 60, LMAX, 1)
    out["floor"] = floor
    print({k: floor[k] for k in ("v1", "v2")}, flush=True)
    for rows, lens in ((60, 8192), (60, 16376), (60, 65536),
                       (60, 131072)):
        for width in ((LMAX,) if lens == 1 else (lens, LMAX)):
            rec = {"lens": lens, "width": width}
            for flag in ("0", "1"):
                rec["v1" if flag == "0" else "v2"] = measure(flag, rows, width, lens)
            rec["delta_ms_per_step"] = round(
                rec["v1"]["median_ms_per_step"] - rec["v2"]["median_ms_per_step"], 4)
            rec["speedup"] = round(
                rec["v1"]["median_ms_per_step"] / rec["v2"]["median_ms_per_step"], 2)
            # Launch floor: the same v2 pipeline at lens=1 (same grid).
            floor = out["floor"]
            rec["util_vs_floor_pct"] = round(
                floor["v2"]["median_ms_per_step"] / rec["v2"]["median_ms_per_step"] * 100, 1)
            rec["util_v1_vs_floor_pct"] = round(
                floor["v1"]["median_ms_per_step"] / rec["v1"]["median_ms_per_step"] * 100, 1)
            bytes_ = rows * lens * 4
            rec["traffic_roofline_us"] = round(bytes_ / 1500e9 * 1e6, 2)
            rec["traffic_util_v2_pct"] = round(
                rec["traffic_roofline_us"] / rec["v2"]["us_per_call"] * 100, 1)
            out["shapes"].append(rec)
            print({k: rec[k] for k in ("lens", "width", "delta_ms_per_step",
                                       "speedup", "util_vs_floor_pct")},
                  flush=True)
    json.dump(out, open("runs/run_dev_stopwindow/token_topk_graph.json", "w"),
              indent=2, default=str)


if __name__ == "__main__":
    main()
