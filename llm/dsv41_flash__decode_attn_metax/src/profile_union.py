#!/usr/bin/env python3
"""Capture a torch-profiler trace of the union kernel (or deployed) on the
verify case, and summarize kernel events incl. grid/block args if present."""
import argparse, json, os, sys, statistics
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import union_ab as U

def build_inputs(case, splits=4):
    q, kv, idx = case["q"], case["kv"], case["idx"]
    q8 = q[:, :, :8, :].contiguous()
    unions, ulens = [], []
    for r in range(U.B):
        u = torch.unique(idx[r].reshape(-1).long())
        ulens.append(u.numel()); unions.append(u)
    Umax = ((max(ulens) + 15) // 16) * 16
    uidx = torch.full((U.B, 1, Umax), -1, dtype=torch.int32, device=q.device)
    mask = torch.zeros((U.B, Umax), dtype=torch.uint8, device=q.device)
    for r in range(U.B):
        u = unions[r]
        uidx[r, 0, :u.numel()] = u.to(torch.int32)
        for t in range(U.T):
            pos = torch.searchsorted(u, idx[r, t].long())
            mask[r, pos] |= (1 << t)
    meta_c, ns_c, S = U.build_meta(Umax, splits)
    return q8, kv, uidx, mask, meta_c.to(q.device), ns_c.to(q.device), S

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["ours", "deployed"], default="ours")
    ap.add_argument("--splits", type=int, default=4)
    ap.add_argument("--case", default="runs/mctlass_union/case.pt")
    ap.add_argument("--out", default="runs/mctlass_union/prof")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    case = U.load_case(args.case)
    import flash_mla_cuda
    if args.mode == "ours":
        q8, kv, uidx, mask, meta, ns, S = build_inputs(case, args.splits)
        def call():
            return flash_mla_cuda.union_sparse_decode(
                q8, U.cache_view(kv), uidx, mask, U.D, U.D ** -0.5, S, meta, ns)
    else:
        q, kv, idx, sink = case["q"], case["kv"], case["idx"], case["sink"]
        M = U.B * U.T
        q64 = q.reshape(M, 1, U.HQ64, U.D).contiguous()
        idx_m = idx.reshape(M, 1, U.TOPK).contiguous()
        lens = torch.full((M,), U.TOPK, dtype=torch.int32, device=q.device)
        valid = torch.zeros((M, 1, 1), dtype=torch.bool, device=q.device)
        def call():
            return flash_mla_cuda.sparse_decode_fwd(
                q64, U.cache_view(kv), idx_m, lens, sink, None, None, None,
                None, None, U.D, U.D ** -0.5, valid, None, False)
    for _ in range(5):
        call()
    torch.cuda.synchronize()
    from torch.profiler import profile, ProfilerActivity
    trace_path = os.path.join(args.out, "trace_%s.json" % args.mode)
    with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU],
                 record_shapes=False) as prof:
        for _ in range(10):
            call()
        torch.cuda.synchronize()
    prof.export_chrome_trace(trace_path)
    ev = json.load(open(trace_path))["traceEvents"]
    kers = [e for e in ev if e.get("cat") == "kernel"]
    agg = {}
    for e in kers:
        k = e["name"]
        a = agg.setdefault(k, {"calls": 0, "us": 0.0, "args": e.get("args", {})})
        a["calls"] += 1
        a["us"] += e.get("dur", 0.0)
    rows = sorted(agg.items(), key=lambda kv: -kv[1]["us"])
    res = {"mode": args.mode, "splits": args.splits, "trace": trace_path,
           "kernels": [{"name": n, "calls": a["calls"],
                        "us_total": a["us"], "us_per_call": a["us"] / 10.0,
                        "args": a["args"]} for n, a in rows]}
    print(json.dumps(res, indent=1)[:4000])
    json.dump(res, open(os.path.join(args.out, "summary_%s.json" % args.mode), "w"), indent=2)

if __name__ == "__main__":
    main()
