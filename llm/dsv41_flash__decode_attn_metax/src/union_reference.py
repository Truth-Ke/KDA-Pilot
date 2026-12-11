#!/usr/bin/env python3
"""Union-KV reference for the mcTlass sparse-MLA rewrite (milestone 1).

The deployed kernel maps `batch_id` to one query token, so the 4 verify tokens
of a request each read their own topk KV. The rewrite groups a request's
queries and loads the union of their topk indices once, masking per query.
This file is the independent FP32 reference for that algorithm; it must match
naive per-query attention exactly (to fp32 rounding) before any kernel work.

Layouts here are gathered KV (`kv[s_kv, d]`). The kernel will read the paged
cache directly; page addressing is not part of the math.

Usage:
    python3 src/union_reference.py            # CPU self-test, prints max error
"""

import math

import torch


def _lse_and_out(q, k, v, idx, topk_len, scale, sink=None):
    """Naive per-query attention over the query's own valid indices (fp32)."""
    h, d = q.shape
    idx = idx[:topk_len].long()
    kk = k[idx]                    # [S, d]
    vv = v[idx]                    # [S, d]
    logits = (q @ kk.T) * scale    # [h, S]
    if sink is not None:
        # sink is a zero-value key with logit `sink` per head:
        # out = sum_j p_j v_j * exp(lse)/(exp(lse)+exp(sink)) is equivalent.
        m = logits.max(dim=-1, keepdim=True).values
        e = torch.exp(logits - m)
        lse = m.squeeze(-1) + torch.log(e.sum(dim=-1))
        out = (e @ vv) / e.sum(dim=-1, keepdim=True)
        scale_sink = (torch.exp(lse) /
                      (torch.exp(lse) + torch.exp(sink))).unsqueeze(-1)
        out = out * scale_sink
        return out
    m = logits.max(dim=-1, keepdim=True).values
    e = torch.exp(logits - m)
    return (e @ vv) / e.sum(dim=-1, keepdim=True)


def union_attention(q, k, v, indices, topk_lens, scale, sink=None):
    """Union-shared attention for a group of queries of one request.

    q: [Q, h, d]; indices: [Q, topk]; topk_lens: [Q]. The union of the valid
    indices is loaded once; each query masks the union to its own set.
    Returns [Q, h, d], fp32.
    """
    q = q.float(); k = k.float(); v = v.float()
    lens = [int(x) for x in topk_lens]
    valid = [set(indices[i, :lens[i]].tolist()) for i in range(q.shape[0])]
    union = sorted(set().union(*valid)) if valid else []
    union_t = torch.tensor(union, dtype=torch.long)
    kk = k[union_t]                # [U, d]
    vv = v[union_t]
    pos = {t: j for j, t in enumerate(union)}
    out = torch.empty(q.shape[0], q.shape[1], v.shape[1], dtype=torch.float32)
    for i in range(q.shape[0]):
        mask = torch.full((len(union),), float("-inf"))
        for t in valid[i]:
            mask[pos[t]] = 0.0
        logits = (q[i] @ kk.T) * scale + mask   # [h, U]
        m = logits.max(dim=-1, keepdim=True).values
        e = torch.exp(logits - m)
        p = e / e.sum(dim=-1, keepdim=True)
        o = p @ vv
        if sink is not None:
            lse = m.squeeze(-1) + torch.log(e.sum(dim=-1))
            scale_sink = (torch.exp(lse) /
                          (torch.exp(lse) + torch.exp(sink))).unsqueeze(-1)
            o = o * scale_sink
        out[i] = o
    return out


def naive_group(q, k, v, indices, topk_lens, scale, sink=None):
    return torch.stack([
        _lse_and_out(q[i], k, v, indices[i], int(topk_lens[i]), scale, sink)
        for i in range(q.shape[0])
    ])


def self_test(seed=0, d=64, h=4, s_kv=1024, q_per_req=4, topk=128,
              n_req=3, sink_scale=1.0):
    torch.manual_seed(seed)
    q = torch.randn(n_req * q_per_req, h, d)
    k = torch.randn(s_kv, d)
    v = torch.randn(s_kv, d)
    sink = torch.randn(h) * sink_scale
    total_err = 0.0
    for r in range(n_req):
        sl = slice(r * q_per_req, (r + 1) * q_per_req)
        # production-like: tokens share most of the context but not all
        base = torch.randperm(s_kv)[: topk + 8]
        idx = torch.zeros(q_per_req, topk, dtype=torch.long)
        lens = []
        for i in range(q_per_req):
            L = topk - (i % 3)
            idx[i, :L] = base[:L]
            lens.append(L)
        lens = torch.tensor(lens)
        ref = naive_group(q[sl], k, v, idx, lens, d ** -0.5)
        uni = union_attention(q[sl], k, v, idx, lens, d ** -0.5)
        err = (ref - uni).abs().max().item()
        total_err = max(total_err, err)
    print(f"union vs naive fp32 max_abs_err = {total_err:.3e}")
    assert total_err < 1e-5, "union algorithm does not match naive attention"
    # sink equivalence check
    torch.manual_seed(seed + 1)
    q = torch.randn(q_per_req, h, d); idx = torch.stack(
        [torch.randperm(s_kv)[:topk] for _ in range(q_per_req)])
    lens = torch.full((q_per_req,), topk)
    ref = naive_group(q, k, v, idx, lens, d ** -0.5, sink)
    uni = union_attention(q, k, v, idx, lens, d ** -0.5, sink)
    err = (ref - uni).abs().max().item()
    print(f"union vs naive with sink max_abs_err = {err:.3e}")
    assert err < 1e-5
    print("milestone-1 reference: PASS")


if __name__ == "__main__":
    self_test()
