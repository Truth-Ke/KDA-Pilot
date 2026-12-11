"""P2 A/B: prefill selection writeback — torch `write_prefill` vs Triton finish.

Shapes from the trace's bs=14 EXTEND step: 14 requests, rows 176-188,
k=512, lc=8384. Each case: selected positions (unordered, int64, -1 padded),
per-position pool `slots [lc]`, per-row `lens` (causal ramp), token row ids.

Torch reference is `write_prefill` (`scoring.py:430-445`) with the caller's
`-1 -> lc` mask; the Triton path is `finish_prefill_triton` (nv port), which
also accepts raw -1. Outputs sorted ascending by construction; compared
elementwise (raw and page), plus a raw-(-1) variant.
"""
import argparse
import json
import statistics
import sys
import time

import torch

sys.path.insert(0, "/root/kda-tasks/prefill-sparse-attn-c550/src")
from phase2_p2_write_prefill import finish_prefill_triton

K = 512
LC = 8384
REQ_ROWS = [176, 176, 178, 178, 178, 179, 179, 181, 181, 181, 181, 184, 187, 188]
TOTAL = sum(REQ_ROWS)


def build(seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    slots = torch.randint(0, 1 << 20, (LC,), generator=g, dtype=torch.int32).cuda()
    cases = []
    start = 0
    for r in REQ_ROWS:
        tok = torch.arange(start, start + r, dtype=torch.int32).cuda()
        lens = (LC - r + 1 + torch.arange(r, dtype=torch.int32)).cuda()
        # unordered selected positions in [0, lc), k per row
        idx = torch.stack([
            torch.randperm(LC, generator=g)[:K] for _ in range(r)
        ]).to(torch.int64).cuda()
        cases.append({"tok": tok, "lens": lens, "idx": idx, "rows": r})
        start += r
    return slots, cases


def torch_write(cases, slots):
    raw = torch.full((TOTAL, K), -1, dtype=torch.int32, device="cuda")
    page = torch.full((TOTAL, K), -1, dtype=torch.int32, device="cuda")
    for c in cases:
        idx = c["idx"].sort(dim=-1).values
        reach = idx < c["lens"][:, None]
        page[c["tok"], :K] = torch.where(
            reach, slots[idx.clamp_max(LC - 1)], -1
        ).to(torch.int32)
        raw[c["tok"], :K] = torch.where(reach, idx, -1).to(torch.int32)
    return raw, page


def triton_write(cases, slots):
    raw = torch.full((TOTAL, K), -1, dtype=torch.int32, device="cuda")
    page = torch.full((TOTAL, K), -1, dtype=torch.int32, device="cuda")
    for c in cases:
        finish_prefill_triton(c["idx"], slots, c["tok"], c["lens"], raw, page, LC)
    return raw, page


def compare(a, b):
    return int((a != b).sum()), int(a.numel())


def time_path(fn, repeat=3):
    fn()
    torch.cuda.synchronize()
    fn()
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        fn()
        torch.cuda.synchronize()
    keys = prof.key_averages()
    cpu_self = sum(e.self_cpu_time_total for e in keys)
    dev = sum(e.device_time_total for e in keys)
    top = sorted(((e.device_time_total, e.key) for e in keys
                  if e.device_time_total > 0), reverse=True)[:5]
    walls = []
    for _ in range(repeat):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        t1 = time.perf_counter()
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        walls.append({"cpu_launch_ms": (t1 - t0) * 1e3, "wall_ms": (t2 - t0) * 1e3})
    return {"cpu_self_ms": cpu_self / 1e3, "device_ms": dev / 1e3,
            "device_top": [{"us": us, "kernel": k[:110]} for us, k in top],
            "wall_passes": walls}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    print("torch", torch.__version__, "device", torch.cuda.get_device_name(0),
          flush=True)
    slots, cases = build()
    print(f"cases={len(cases)} rows={TOTAL} k={K} lc={LC}", flush=True)

    rt, pt = torch_write(cases, slots)
    rj, pj = triton_write(cases, slots)
    diff_raw, n = compare(rt, rj)
    diff_page, _ = compare(pt, pj)
    print(f"CORRECT raw_diff={diff_raw}/{n} page_diff={diff_page}/{n}", flush=True)

    # raw -1 padding variant: caller masks -1 -> lc for torch; kernel takes -1
    c = cases[0]
    idx_bad = c["idx"].clone()
    idx_bad[0, :8] = -1
    masked = idx_bad.masked_fill(idx_bad < 0, LC)
    raw_t = torch.full((c["rows"], K), -1, dtype=torch.int32, device="cuda")
    page_t = torch.full((c["rows"], K), -1, dtype=torch.int32, device="cuda")
    s = masked.sort(dim=-1).values
    reach = s < c["lens"][:, None]
    page_t[:] = torch.where(reach, slots[s.clamp_max(LC - 1)], -1).to(torch.int32)
    raw_t[:] = torch.where(reach, s, -1).to(torch.int32)
    raw_j = torch.full((c["rows"], K), -1, dtype=torch.int32, device="cuda")
    page_j = torch.full((c["rows"], K), -1, dtype=torch.int32, device="cuda")
    finish_prefill_triton(idx_bad, slots, torch.arange(c["rows"], dtype=torch.int32).cuda(),
                          c["lens"], raw_j, page_j, LC)
    print(f"RAW_MINUS1 raw_diff={int((raw_t != raw_j).sum())} "
          f"page_diff={int((page_t != page_j).sum())}", flush=True)

    res = {"cases": len(cases), "rows": TOTAL, "k": K, "lc": LC,
           "correct": {"raw_diff": diff_raw, "page_diff": diff_page},
           "runs": {}}
    res["runs"]["torch"] = time_path(lambda: torch_write(cases, slots))
    print("TORCH", json.dumps(res["runs"]["torch"], indent=1), flush=True)
    res["runs"]["triton"] = time_path(lambda: triton_write(cases, slots))
    print("TRITON", json.dumps(res["runs"]["triton"], indent=1), flush=True)
    t, r = res["runs"]["torch"], res["runs"]["triton"]
    med = lambda x: statistics.median([w["wall_ms"] for w in x["wall_passes"]])
    res["ratio"] = {"wall": med(t) / max(med(r), 1e-9),
                    "cpu_self": t["cpu_self_ms"] / max(r["cpu_self_ms"], 1e-9),
                    "device": t["device_ms"] / max(r["device_ms"], 1e-9)}
    print("RATIO", json.dumps(res["ratio"], indent=1), flush=True)
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(res, fh, indent=1)
        print("wrote", args.out, flush=True)
    ok = diff_raw == 0 and diff_page == 0
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
