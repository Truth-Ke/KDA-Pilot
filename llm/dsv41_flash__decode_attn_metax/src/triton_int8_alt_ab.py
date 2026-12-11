#!/usr/bin/env python3
"""Gate-0 re-open A/B: Triton sparse-MLA decode vs deployed flash_mla (int8 KV).

Selectable alternative in the tree:
  --kv-cache-dtype int8  +  KVLayout.V4 (default)  +  SGLANG_DSV4_TRITON_FLASHMLA_KV=1
  -> deepseek_v4_backend.py `use_triton_decode` -> flash_mla_sparse_decode_triton.

Both operators are run on identical int8-V4 caches with the exact physical
layout the pool and kernels use:
  data row  = 448 int8 NoPE + 64 bf16 RoPE (576 B)
  scale row = 7 fp32 scales + 4 B pad (32 B), after all data rows in the page
  page      = page_size data rows, then page_size scale rows, padded to 576 B.

Shapes: decode buckets bs 1..15, draft M=3*bs, verify M=4*bs (TP8-padded 64
heads, topk 640). Outputs compared; CUDA-graph replay timing; per-shape
util_pct and operator speedup vs the deployed kernel.
"""

import json
import os
import statistics
import sys
import time

import torch

PEAK_BF16_TFLOPS = 280.0
HBM_ACH_GBS = 1558.0
PAGE = 256
DATA_BYTES = 576          # 448 int8 nope + 64 bf16 rope
SCALE_BYTES = 32          # 7 fp32 + pad
BYTES_PER_TOKEN = DATA_BYTES + SCALE_BYTES  # 608
PAGE_BYTES = -(-(PAGE * BYTES_PER_TOKEN) // 576) * 576  # 156096


def build_int8_cache(pages=64, seed=0, device="cuda"):
    g = torch.Generator(device=device); g.manual_seed(seed)
    flat = torch.zeros(pages * PAGE_BYTES, dtype=torch.int8, device=device)
    rows = torch.arange(pages * PAGE, device=device)
    page = rows // PAGE
    slot = rows % PAGE
    data_base = page * PAGE_BYTES + slot * DATA_BYTES
    # NoPE: 448 int8 values per row
    nope = torch.randint(-127, 127, (rows.numel(), 448), generator=g,
                         device=device, dtype=torch.int8)
    flat[data_base[:, None] + torch.arange(448, device=device)[None, :]] = nope
    # RoPE: 64 bf16 values at byte offset 448
    rope = (torch.randn(rows.numel(), 64, generator=g, device=device) * 0.1
            ).to(torch.bfloat16)
    flat_bf16 = flat.view(torch.bfloat16)
    rope_idx = (data_base + 448) // 2
    flat_bf16[rope_idx[:, None] + torch.arange(64, device=device)[None, :]] = rope
    # Scales: 7 fp32 + pad at page*PAGE_BYTES + PAGE*DATA_BYTES + slot*32
    scales = (torch.rand(rows.numel(), 8, generator=g, device=device) * 0.01
              + 1e-3)
    flat_f32 = flat.view(torch.float32)
    sc_idx = (page * PAGE_BYTES + PAGE * DATA_BYTES + slot * SCALE_BYTES) // 4
    flat_f32[sc_idx[:, None] + torch.arange(8, device=device)[None, :]] = scales
    view = flat.as_strided((pages, PAGE, 1, BYTES_PER_TOKEN),
                           (PAGE_BYTES, BYTES_PER_TOKEN, BYTES_PER_TOKEN, 1))
    return flat, view


def build_case(m_tokens, topk=640, pages=64, seed=0):
    g = torch.Generator(device="cuda"); g.manual_seed(seed)
    q = (torch.randn(m_tokens, 1, 64, 512, generator=g, device="cuda",
                     dtype=torch.bfloat16) * 0.1)
    # indices per query token: contiguous windows (production-like locality)
    span = pages * PAGE
    idx = torch.empty(m_tokens, 1, topk, dtype=torch.int32, device="cuda")
    for t in range(m_tokens):
        base = (t * 256) % max(span - topk - 1, 1)
        idx[t, 0] = torch.arange(base, base + topk, device="cuda",
                                 dtype=torch.int32)
    lens = torch.full((m_tokens,), topk, dtype=torch.int32, device="cuda")
    sink = torch.zeros(64, dtype=torch.float32, device="cuda")
    return dict(q=q, idx=idx, lens=lens, sink=sink)


def deployed(case, cache_view, m):
    import flash_mla_cuda
    return flash_mla_cuda.sparse_decode_fwd(
        case["q"], cache_view, case["idx"], case["lens"], case["sink"],
        None, None, None, None, None, 512, 512 ** -0.5,
        torch.zeros((m, 1, 1), dtype=torch.bool, device="cuda"),
        None, True)[0]


def alt(case, cache_view, m=None):
    from sglang.kernels.ops.attention.flash_mla_sm120_triton import (
        flash_mla_sparse_decode_triton)
    return flash_mla_sparse_decode_triton(
        q=case["q"], k_cache=cache_view, indices=case["idx"],
        topk_length=case["lens"], attn_sink=case["sink"],
        head_dim_v=512, softmax_scale=512 ** -0.5)[0]


def capture(fn, case, cache_view, m, n):
    fn(case, cache_view, m); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(n):
            fn(case, cache_view, m)
    return g


def time_graph(g, n, replays):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(replays):
        g.replay()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / replays / n * 1e6


def roofline(m, topk=640, h_q=64, d=512, bytes_per_token=BYTES_PER_TOKEN):
    flops = 4.0 * m * h_q * topk * d
    kv = m * topk * bytes_per_token
    qo = 2 * m * h_q * d * 2
    t_c = flops / (PEAK_BF16_TFLOPS * 1e12) * 1e6
    t_m = (kv + qo) / (HBM_ACH_GBS * 1e9) * 1e6
    return {"flops_gflop": flops / 1e9, "bytes_mb": (kv + qo) / 1e6,
            "compute_us": t_c, "mem_us": t_m, "roofline_us": max(t_c, t_m),
            "bound": "compute" if t_c >= t_m else "bandwidth"}


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else "runs/triton_int8_alt/ab.json"
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    props = torch.cuda.get_device_properties(0)
    res = {"device": props.name, "sm": props.multi_processor_count,
           "layout": {"page": PAGE, "data_bytes": DATA_BYTES,
                      "scale_bytes": SCALE_BYTES,
                      "bytes_per_token": BYTES_PER_TOKEN,
                      "page_bytes": PAGE_BYTES},
           "alt": "flash_mla_sparse_decode_triton via SGLANG_DSV4_TRITON_FLASHMLA_KV=1 + int8 KV + KVLayout.V4",
           "deployed": "flash_mla_cuda.sparse_decode_fwd, is_fp8_kvcache=True"}
    flat, cache = build_int8_cache()

    shape_rows = []
    groups = 3
    n_calls, replays = 10, 8
    shapes = [("decode", b) for b in (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 15)]
    shapes += [("draft", 3 * b) for b in (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 15)]
    shapes += [("verify", 4 * b) for b in (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 15)]
    for kind, m in shapes:
        key = f"{kind}_m{m}"
        try:
            case = build_case(m)
            ref = deployed(case, cache, m)
            alt_out = alt(case, cache)
            torch.cuda.synchronize()
            d = (alt_out.float() - ref.float()).abs()
            corr = {"max_abs": float(d.max()), "mean_abs": float(d.mean()),
                    "bitwise_equal": bool(torch.equal(alt_out, ref))}
            gd = capture(deployed, case, cache, m, n_calls)
            ga = capture(alt, case, cache, m, n_calls)
            for g in (gd, ga):
                for _ in range(2):
                    g.replay()
            torch.cuda.synchronize()
            td, ta = [], []
            for _ in range(groups):
                a1 = time_graph(gd, n_calls, replays)
                b1 = time_graph(ga, n_calls, replays)
                b2 = time_graph(ga, n_calls, replays)
                a2 = time_graph(gd, n_calls, replays)
                td += [a1, a2]; ta += [b1, b2]
            md, ma = statistics.median(td), statistics.median(ta)
            rl = roofline(m)
            util = 100.0 * rl["roofline_us"] / ma
            sp = md / ma
            row = {"shape": key, "m_tokens": m, "deployed_us": md,
                   "alt_us": ma, "operator_speedup": sp,
                   "roofline_us": rl["roofline_us"], "bound": rl["bound"],
                   "alt_util_pct": util,
                   "deployed_util_pct": 100.0 * rl["roofline_us"] / md,
                   "max_abs": corr["max_abs"], "mean_abs": corr["mean_abs"],
                   "bitwise_equal": corr["bitwise_equal"],
                   "accept": (util >= 85.0) or (util >= 70.0 and sp >= 1.05)}
            shape_rows.append(row)
            print(f"{key:12s} dep {md:8.2f} alt {ma:8.2f} sp {sp:6.3f} "
                  f"util {util:5.1f}% max_abs {corr['max_abs']:.4f}")
            del case, gd, ga
            torch.cuda.empty_cache()
        except Exception as e:  # noqa: BLE001
            shape_rows.append({"shape": key, "error": repr(e)})
            print(f"{key} ERROR: {e!r}")
    res["shapes"] = shape_rows
    ok = [r for r in shape_rows if "operator_speedup" in r]
    if ok:
        res["summary"] = {
            "n": len(ok),
            "speedup_min": min(r["operator_speedup"] for r in ok),
            "speedup_median": statistics.median(r["operator_speedup"] for r in ok),
            "speedup_max": max(r["operator_speedup"] for r in ok),
            "util_median": statistics.median(r["alt_util_pct"] for r in ok),
            "util_max": max(r["alt_util_pct"] for r in ok),
            "accepted_shapes": [r["shape"] for r in ok if r["accept"]],
            "above_70": [r["shape"] for r in ok if r["alt_util_pct"] >= 70.0],
        }
        print("SUMMARY", json.dumps(res["summary"], indent=1))
    json.dump(res, open(out_path, "w"), indent=2)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
