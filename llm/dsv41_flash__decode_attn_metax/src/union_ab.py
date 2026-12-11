#!/usr/bin/env python3
"""Union-KV sparse MLA: our kernel vs deployed flash_mla, same case.

--mode ours      : build/run the workspace kernel (flash_mla_cuda.union_sparse_decode)
--mode deployed  : run the deployed extension (flash_mla_cuda.sparse_decode_fwd)
The case is built once (--case) and reused. Reference = per-token torch attention.
"""
import argparse, json, os, statistics, time
import torch

B, T, HQ64, D, TOPK, PAGE, PAGES = 15, 4, 64, 512, 640, 256, 64
WINDOW = 900

def build_case(path, device="cuda"):
    g = torch.Generator(device=device); g.manual_seed(1234)
    q = (torch.randn(B, T, HQ64, D, generator=g, device=device,
                     dtype=torch.bfloat16) * 0.1)
    kv = (torch.randn(PAGES * PAGE, D, generator=g, device=device,
                      dtype=torch.bfloat16) * 0.1)
    idx = torch.empty(B, T, TOPK, dtype=torch.int32, device=device)
    for r in range(B):
        base = (r * 800) % (PAGES * PAGE - WINDOW)
        for t in range(T):
            perm = torch.randperm(WINDOW, generator=g, device=device)[:TOPK] + base
            idx[r, t] = perm
    sink = torch.zeros(HQ64, dtype=torch.float32, device=device)
    torch.save({"q": q.cpu(), "kv": kv.cpu(), "idx": idx.cpu(), "sink": sink.cpu()}, path)

def load_case(path, device="cuda"):
    c = torch.load(path, weights_only=True)
    return {k: v.to(device) for k, v in c.items()}

def cache_view(kv):
    return kv.view(PAGES, PAGE, 1, D)

def reference(case):
    q, kv, idx = case["q"], case["kv"], case["idx"]
    scale = D ** -0.5
    out = torch.empty(B, T, 8, D, dtype=torch.float32, device=q.device)
    for r in range(B):
        for t in range(T):
            k_sel = kv[idx[r, t].long()].float()
            logits = (q[r, t, :8].float() @ k_sel.T) * scale
            p = torch.softmax(logits, dim=-1)
            out[r, t] = p @ k_sel[:, :D]
    return out

def time_eager(fn, n=50, warm=5):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    st = torch.cuda.Event(enable_timing=True); en = torch.cuda.Event(enable_timing=True)
    st.record()
    for _ in range(n):
        fn()
    en.record(); torch.cuda.synchronize()
    return st.elapsed_time(en) / n * 1e3  # us

def build_meta(U, splits):
    import math
    n_blocks = U // 16
    S = splits if splits > 0 else max(1, (104 + B - 1) // B)
    S = min(S, n_blocks)
    bps = (n_blocks + S - 1) // S
    S = (n_blocks + bps - 1) // bps
    meta = torch.zeros(B * S, 8, dtype=torch.int32)
    ns = torch.zeros(B + 1, dtype=torch.int32)
    for r in range(B):
        ns[r] = r * S
        for sp in range(S):
            bgn = sp * bps
            meta[r * S + sp] = torch.tensor(
                [r, bgn, r, min(bgn + bps, n_blocks), sp, 0, 0, 0],
                dtype=torch.int32)
    ns[B] = B * S
    return meta, ns, S

def run_ours(case, splits=0):
    import flash_mla_cuda
    q, kv, idx = case["q"], case["kv"], case["idx"]
    q8 = q[:, :, :8, :].contiguous()
    unions, ulens = [], []
    for r in range(B):
        u = torch.unique(idx[r].reshape(-1).long())
        ulens.append(u.numel())
        unions.append(u)
    U = ((max(ulens) + 15) // 16) * 16
    uidx = torch.full((B, 1, U), -1, dtype=torch.int32, device=q.device)
    mask = torch.zeros((B, U), dtype=torch.uint8, device=q.device)
    for r in range(B):
        u = unions[r]
        uidx[r, 0, :u.numel()] = u.to(torch.int32)
        for t in range(T):
            pos = torch.searchsorted(u, idx[r, t].long())
            mask[r, pos] |= (1 << t)
    meta_c, ns_c, S = build_meta(U, splits)
    meta = meta_c.to(q.device); ns = ns_c.to(q.device)
    def call_pre():
        out, lse = flash_mla_cuda.union_sparse_decode(
            q8, cache_view(kv), uidx, mask, D, D ** -0.5, S, meta, ns)
        return out
    def call_full():
        out, lse = flash_mla_cuda.union_sparse_decode(
            q8, cache_view(kv), uidx, mask, D, D ** -0.5, S)
        return out
    out = call_pre()
    us_pre = time_eager(call_pre)
    us_full = time_eager(call_full)
    return out.view(B, T, 8, D).float(), us_pre, {
        "union_sizes": ulens, "U": U, "splits": S,
        "us_premeta": us_pre, "us_full": us_full}

def run_deployed(case):
    import flash_mla_cuda
    q, kv, idx, sink = case["q"], case["kv"], case["idx"], case["sink"]
    M = B * T
    q64 = q.reshape(M, 1, HQ64, D).contiguous()
    idx_m = idx.reshape(M, 1, TOPK).contiguous()
    lens = torch.full((M,), TOPK, dtype=torch.int32, device=q.device)
    valid = torch.zeros((M, 1, 1), dtype=torch.bool, device=q.device)
    def call():
        out = flash_mla_cuda.sparse_decode_fwd(
            q64, cache_view(kv), idx_m, lens, sink, None, None, None, None,
            None, D, D ** -0.5, valid, None, False)[0]
        return out
    out = call()
    us = time_eager(call)
    return out[:, 0, :8, :].reshape(B, T, 8, D).float(), us, {}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["case", "ours", "deployed"], required=True)
    ap.add_argument("--case", default="runs/mctlass_union/case.pt")
    ap.add_argument("--out", default=None)
    ap.add_argument("--splits", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.case) or ".", exist_ok=True)
    if args.mode == "case":
        build_case(args.case); print("wrote", args.case); return
    case = load_case(args.case)
    torch.cuda.synchronize()
    res = {"mode": args.mode, "device": torch.cuda.get_device_name(0)}
    t0 = time.perf_counter()
    out = run_ours(case, args.splits) if args.mode == "ours" else run_deployed(case)
    torch.cuda.synchronize()
    res["wall_s"] = time.perf_counter() - t0
    o, us, extra = out
    torch.save(o.cpu(), (args.out or "runs/mctlass_union/%s.pt" % args.mode))
    ref = reference(case)
    d = (o - ref).abs()
    res.update(extra)
    res["us_per_call"] = us
    res["max_abs_vs_ref"] = float(d.max()); res["mean_abs_vs_ref"] = float(d.mean())
    print(json.dumps(res, indent=1))
    json.dump(res, open((args.out or "runs/mctlass_union/%s.pt" % args.mode) + ".json", "w"),
              indent=2)

if __name__ == "__main__":
    main()
