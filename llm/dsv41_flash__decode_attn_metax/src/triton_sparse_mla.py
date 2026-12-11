#!/usr/bin/env python3
"""Triton prototype: sparse MLA decode/verify with 8 real heads and union-KV.

Deployed kernel contract (production): q is zero-padded to 64 heads (8 real at
TP8) and each query token reads its own topk KV, so the operator is far from
the bandwidth roofline. This prototype:
  - uses the 8 real local heads (plus optional row padding to a tl.dot tile),
  - groups the S_Q verify/draft tokens of a request into one program so the
    request's KV union is loaded once (prototype assumes the tokens share the
    index list; production needs the per-token mask),
  - keeps fp32 softmax and the attn_sink semantics.

It is compared against the deployed flash_mla extension on the same data and
timed with CUDA-graph replay. Stop-window only (GPU5 / taskset 160-175).
"""

import json
import math
import os
import statistics
import sys
import time

import torch
import triton
import triton.language as tl

PEAK_BF16_TFLOPS = 280.0
HBM_ACH_GBS = 1558.0


@triton.jit
def _sparse_mla_fwd_kernel(Q, KV, IDX, LENS, SINK, OUT,
                           TOPK: tl.constexpr, S_Q: tl.constexpr,
                           HQ: tl.constexpr, D: tl.constexpr,
                           SCALE: tl.constexpr, BLOCK_M: tl.constexpr,
                           BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    blk = tl.program_id(1)
    rows = blk * BLOCK_M + tl.arange(0, BLOCK_M)
    nrows = S_Q * HQ
    valid_row = rows < nrows
    t = rows // HQ
    h = rows % HQ
    # Q is [B, S_Q, HQ, D]
    q_off = ((pid * S_Q + t) * HQ + h) * D
    d = tl.arange(0, D)
    q = tl.load(Q + q_off[:, None] + d[None, :],
                mask=valid_row[:, None], other=0.0)
    ln = tl.load(LENS + pid)
    # indices are shared by the request's S_Q tokens in this prototype
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)
    for n0 in range(0, TOPK, BLOCK_N):
        n = n0 + tl.arange(0, BLOCK_N)
        mask_n = n < ln
        idx = tl.load(IDX + pid * TOPK + n, mask=mask_n, other=0)
        kv = tl.load(KV + idx[:, None] * D + d[None, :],
                     mask=mask_n[:, None], other=0.0)
        logits = tl.dot(q, tl.trans(kv)) * SCALE
        logits = tl.where(mask_n[None, :], logits, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(logits, axis=1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(logits - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(q.dtype), kv)
        m_i = m_new
    out = acc / l_i[:, None]
    sink = tl.load(SINK + h, mask=valid_row, other=0.0)
    lse = m_i + tl.log(l_i)
    scale_sink = tl.exp(lse) / (tl.exp(lse) + tl.exp(sink))
    out = out * scale_sink[:, None]
    tl.store(OUT + q_off[:, None] + d[None, :], out.to(q.dtype),
             mask=valid_row[:, None])


def triton_sparse_mla(q, kv, idx, lens, sink, scale, block_m=16, block_n=32):
    """q [B,S_Q,HQ,D] bf16, kv [S,D] bf16, idx [B,TOPK] int32, lens [B]."""
    B, S_Q, HQ, D = q.shape
    TOPK = idx.shape[1]
    out = torch.empty(B * S_Q, HQ, D, dtype=q.dtype, device=q.device)
    grid = (B, triton.cdiv(S_Q * HQ, block_m))
    _sparse_mla_fwd_kernel[grid](
        q, kv, idx, lens, sink, out,
        TOPK=TOPK, S_Q=S_Q, HQ=HQ, D=D, SCALE=scale,
        BLOCK_M=block_m, BLOCK_N=block_n, num_warps=4, num_stages=1)
    return out


def build_case(B=15, S_Q=4, HQ=8, D=512, TOPK=640, S=8192, seed=0):
    g = torch.Generator(device="cuda"); g.manual_seed(seed)
    q = torch.randn(B, S_Q, HQ, D, generator=g, device="cuda",
                    dtype=torch.bfloat16) * 0.1
    kv = torch.randn(S, D, generator=g, device="cuda", dtype=torch.bfloat16) * 0.1
    idx = torch.stack([torch.randperm(S, generator=g, device="cuda")[:TOPK]
                       for _ in range(B)]).to(torch.int32)
    lens = torch.full((B,), TOPK, dtype=torch.int32, device="cuda")
    sink = torch.randn(HQ, generator=g, device="cuda", dtype=torch.float32)
    return dict(q=q, kv=kv, idx=idx, lens=lens, sink=sink, B=B, S_Q=S_Q,
                HQ=HQ, D=D, TOPK=TOPK)


def deployed_call(case, pad=64):
    """Same attention through the deployed flash_mla extension (padded heads)."""
    import flash_mla_cuda
    q, kv, idx, lens, sink = (case["q"], case["kv"], case["idx"],
                              case["lens"], case["sink"])
    B, S_Q, HQ, D = q.shape
    M = B * S_Q
    q64 = torch.zeros(M, 1, pad, D, dtype=q.dtype, device=q.device)
    q64[:, 0, :HQ, :] = q.reshape(M, HQ, D)
    sink64 = torch.zeros(pad, dtype=torch.float32, device=q.device)
    sink64[:HQ] = sink
    idx_m = idx.repeat_interleave(S_Q, dim=0).reshape(M, 1, case["TOPK"])
    topk_len = lens.repeat_interleave(S_Q).to(torch.int32)
    out, lse, meta, ns = flash_mla_cuda.sparse_decode_fwd(
        q64, _paged_view(kv),
        idx_m, topk_len, sink64, None, None, None, None, None,
        D, D ** -0.5, torch.zeros((M, 1, 1), dtype=torch.bool, device=q.device),
        None, False)
    return out[:, 0, :HQ, :].contiguous()


def _paged_view(kv, page=256):
    # [S, D] -> [blocks, page, 1, D] so the extension's paged contract holds;
    # indices remain flat token ids page*page_size+offset.
    S, D = kv.shape
    blocks = S // page
    return kv[: blocks * page].view(blocks, page, 1, D)


def capture_deployed(case, n):
    deployed_call(case); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(n):
            deployed_call(case)
    return g


def capture_triton(case, n, block_m, block_n):
    triton_sparse_mla(case["q"], case["kv"], case["idx"], case["lens"],
                      case["sink"], case["D"] ** -0.5, block_m, block_n)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(n):
            triton_sparse_mla(case["q"], case["kv"], case["idx"], case["lens"],
                              case["sink"], case["D"] ** -0.5, block_m, block_n)
    return g


def time_graph(g, n, replays):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(replays):
        g.replay()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / replays / n * 1e6


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else "runs/triton_proto/ab.json"
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    case = build_case()
    res = {"case": {k: v for k, v in case.items() if not torch.is_tensor(v)}}
    props = torch.cuda.get_device_properties(0)
    res["device"] = props.name; res["sm"] = props.multi_processor_count

    ref = deployed_call(case)
    # MACA Triton reports 64 KiB shared memory per CTA: q(BM*512*2) +
    # kv(BN*512*2) + fp32 acc(BM*512*4) must fit.
    for bm, bn in ((16, 16), (8, 32), (8, 16)):
        try:
            out = triton_sparse_mla(case["q"], case["kv"], case["idx"],
                                    case["lens"], case["sink"],
                                    case["D"] ** -0.5, bm, bn)
            torch.cuda.synchronize()
            d = (out.float() - ref.float()).abs()
            res[f"triton_bm{bm}_bn{bn}"] = {
                "max_abs": float(d.max()), "mean_abs": float(d.mean()),
                "bitwise_equal": bool(torch.equal(out, ref))}
            print(f"triton bm{bm} bn{bn}: max_abs {d.max().item():.5f} "
                  f"mean {d.mean().item():.6f}")
        except Exception as e:  # noqa: BLE001
            res[f"triton_bm{bm}_bn{bn}"] = {"error": repr(e)}
            print(f"triton bm{bm} bn{bn} FAILED: {e!r}")

    # timing: deployed vs every working triton config, ABBA within each config
    n, replays, groups = 20, 10, 5
    gd = capture_deployed(case, n)
    for _ in range(3):
        gd.replay()
    torch.cuda.synchronize()
    res["timing"] = {}
    for key in [k for k in res if k.startswith("triton") and "error" not in res[k]]:
        bm, bn = [int(x) for x in key.replace("triton_bm", "").split("_bn")]
        gt = capture_triton(case, n, bm, bn)
        for _ in range(3):
            gt.replay()
        torch.cuda.synchronize()
        td, tt = [], []
        for _ in range(groups):
            a1 = time_graph(gd, n, replays); b1 = time_graph(gt, n, replays)
            b2 = time_graph(gt, n, replays); a2 = time_graph(gd, n, replays)
            td += [a1, a2]; tt += [b1, b2]
        md, mt = statistics.median(td), statistics.median(tt)
        res["timing"][key] = {
            "deployed_us": md, "triton_us": mt, "speedup": md / mt,
            "deployed_min": min(td), "triton_min": min(tt),
            "aa_deployed_pct": abs(td[0] - td[1]) / ((td[0] + td[1]) / 2) * 100}
        print(f"{key}: dep {md:.2f} triton {mt:.2f} us speedup {md / mt:.3f}")
        del gt
        torch.cuda.empty_cache()
    # roofline for this prototype: union KV once per request, 8 heads
    flops = 4 * case["B"] * case["S_Q"] * case["HQ"] * case["TOPK"] * case["D"]
    kv_bytes = case["B"] * case["TOPK"] * case["D"] * 2
    qo_bytes = 2 * case["B"] * case["S_Q"] * case["HQ"] * case["D"] * 2
    t_c = flops / (PEAK_BF16_TFLOPS * 1e12) * 1e6
    t_m = (kv_bytes + qo_bytes) / (HBM_ACH_GBS * 1e9) * 1e6
    best = min(res["timing"], key=lambda k: res["timing"][k]["triton_us"]) \
        if res["timing"] else None
    res["roofline"] = {"flops_gflop": flops / 1e9,
                       "kv_mb": kv_bytes / 1e6, "compute_us": t_c,
                       "mem_us": t_m, "roofline_us": max(t_c, t_m),
                       "best_config": best,
                       "triton_util_pct": (100.0 * max(t_c, t_m)
                                           / res["timing"][best]["triton_us"])
                       if best else None}
    print("roofline", res["roofline"])
    json.dump(res, open(out_path, "w"), indent=2)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
