#!/usr/bin/env python3
"""Measure the in-CUDA-graph launch floor on C550 (stop-window only).

The Python-launch floor (~20 us here) includes host dispatch that a captured
graph does not pay per replay. This captures a graph of N tiny kernel launches
and times replays, giving the per-launch floor that applies to the deployed
graph-replayed decode path.
"""

import json
import statistics
import sys
import time

import torch
import triton
import triton.language as tl


@triton.jit
def _tiny(out):
    tl.store(out + tl.program_id(0), 0)


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else "runs/launch_floor/graph.json"
    out = torch.zeros(64, dtype=torch.int32, device="cuda")
    _tiny[(1,)](out)
    torch.cuda.synchronize()
    res = {"device": torch.cuda.get_device_properties(0).name,
           "sm": torch.cuda.get_device_properties(0).multi_processor_count,
           "tool": "triton tiny kernel grid(1,)"}
    for n_launch in (1, 4, 40, 100):
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(n_launch):
                _tiny[(1,)](out)
        for _ in range(3):
            g.replay()
        torch.cuda.synchronize()
        samples = []
        for _ in range(20):
            t0 = time.perf_counter()
            g.replay()
            torch.cuda.synchronize()
            samples.append((time.perf_counter() - t0) * 1e6 / n_launch)
        res[f"graph_{n_launch}_launch_us"] = statistics.median(samples)
        res[f"graph_{n_launch}_min_us"] = min(samples)
    print(json.dumps(res, indent=2))
    json.dump(res, open(out_path, "w"), indent=2)


if __name__ == "__main__":
    main()
