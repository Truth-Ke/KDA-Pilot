#!/usr/bin/env python3
"""A/B the FlashMLA sparse-decode validity hint on C550 (stop-window only).

The deployed Python wrapper always fills indices_all_valid_per_q with False.
The extension accepts a per-query boolean tensor and can skip index-validity
work when every index is valid. This measures the operator-level effect with
CUDA-graph replay at the verify bucket M=60, and checks output equality.

Direct extension call, no wrapper. Graph captures mirror the deployed pattern:
one metadata object per step (the extension's scheduler runs once), 40 calls.
"""

import json
import os
import statistics
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
import sched_meta_ab as S  # noqa: E402


def ext_call(case, meta, ns, valid, out=None):
    import flash_mla_cuda
    return flash_mla_cuda.sparse_decode_fwd(
        case["q"], case["k"], case["idx"], case["topk_len"], case["sink"],
        meta, ns,
        case["xk"], case["xi"], case["xtl"],
        512, 512 ** -0.5, valid, out, False)


def capture(case, k_calls, valid_factory):
    ext_call(case, None, None, valid_factory(), None)  # warm + schedule
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        meta, ns = None, None
        valid = valid_factory()
        for _ in range(k_calls):
            out, lse, meta, ns = ext_call(case, meta, ns, valid, None)
    return g


def time_graph(g, replays):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(replays):
        g.replay()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / replays


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else "runs/valid_hint/hint.json"
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    k, replays, groups = 40, 20, 6
    props = torch.cuda.get_device_properties(0)
    res = {"device": props.name, "sm": props.multi_processor_count,
           "k_calls": k, "replays": replays, "groups": groups,
           "case": "verify M=60, contiguous KV pages, topk 128+512"}
    case = S.build_case(60, n_requests=15, layout="contiguous")
    m = case["m"]
    valid_false = torch.zeros((m, 1, 1), dtype=torch.bool, device="cuda")
    valid_true = torch.ones((m, 1, 1), dtype=torch.bool, device="cuda")

    # eager output equality with identical (extension-generated) metadata
    o0, _, meta0, ns0 = ext_call(case, None, None, valid_false, None)
    o1, _, _, _ = ext_call(case, meta0.clone(), ns0.clone(), valid_true, None)
    torch.cuda.synchronize()
    res["eager_bitwise_equal"] = bool(torch.equal(o0, o1))
    d = (o0.float() - o1.float()).abs()
    res["eager_max_abs"] = float(d.max().item())
    res["eager_mean_abs"] = float(d.mean().item())

    g0 = capture(case, k, lambda: valid_false)
    g1 = capture(case, k, lambda: valid_true)
    for g in (g0, g1):
        for _ in range(3):
            g.replay()
    torch.cuda.synchronize()

    def block(g):
        return time_graph(g, replays) / k * 1e6

    f_t, t_t = [], []
    for _ in range(groups):
        f1 = block(g0); t1 = block(g1)
        t2 = block(g1); f2 = block(g0)
        f_t += [f1, f2]; t_t += [t1, t2]
    mf, mt = statistics.median(f_t), statistics.median(t_t)
    res.update({
        "false_us_per_call": mf, "true_us_per_call": mt,
        "speedup": mf / mt,
        "aa_false_pct": None, "aa_true_pct": None,
        "false_min": min(f_t), "false_max": max(f_t),
        "true_min": min(t_t), "true_max": max(t_t),
    })
    print(json.dumps(res, indent=2))
    json.dump(res, open(out_path, "w"), indent=2)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
