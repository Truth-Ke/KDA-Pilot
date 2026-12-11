"""P0b A/B: prefill publish block selection.

Paths on one 14-request tile (rows from the trace's bs=14 EXTEND step):
  1. torch per-request  — deployed `_publish_tile_blocks` loop with
     `SGLANG_OPT_DSV4_CAND_TOPK_JIT=0` (F.pad/unflatten/amax/topk per request)
  2. JIT per-request    — same loop with the env on (amax8_varlen +
     topk_transform_paged_v2 per request, `ids_jit`)
  3. tile-level fast    — `src/phase2_p0b_publish.publish_tile_blocks_fast`:
     one amax8_varlen (topk=0) + one topk_transform_ragged_v2 per tile

Outputs are unordered block-id sets per row; comparison ignores -1 padding and
order. Finite scores only.
"""
import argparse
import json
import statistics
import sys
import time

import torch

from sglang.srt.environ import envs
from sglang.kernels.ops.attention.dsv4.candidate_blocks import (
    _CAND_TOPK_STATS,
    select_candidate_block_ids,
)

sys.path.insert(0, "/root/kda-tasks/prefill-sparse-attn-c550/src")
from phase2_p0b_publish import publish_tile_blocks_fast

WIDTH = 8384
BS = 8
NK = WIDTH // BS  # 1048 block budget (candidate_topk_blocks=2048 is not binding)
TOPK_BLOCKS = 2048

# 14 requests, rows from the trace's bs=14 step (sum 2527; the step has 2539
# tokens, the 12-token difference is outside the captured consume calls).
REQ_ROWS = [176, 176, 178, 178, 178, 179, 179, 181, 181, 181, 181, 184, 187, 188]


def build_tile(seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    total = sum(REQ_ROWS)
    logits = torch.randn(total, WIDTH, generator=g).float().cuda()
    lens = []
    for r in REQ_ROWS:
        lens.append(WIDTH - r + 1 + torch.arange(r, dtype=torch.int32))
    lens = torch.cat(lens).to("cuda")
    slices, start = [], 0
    for r in REQ_ROWS:
        slices.append((start, start + r))
        start += r
    return logits, lens, slices, total


def zero_stats():
    for k in _CAND_TOPK_STATS:
        _CAND_TOPK_STATS[k] = 0


def stats():
    return dict(_CAND_TOPK_STATS)


def select_torch(logits, lens, slices):
    out = torch.full((logits.shape[0], NK), -1, dtype=torch.int32, device=logits.device)
    with envs.SGLANG_OPT_DSV4_CAND_TOPK_JIT.override(False):
        for a, b in slices:
            s = logits[a:b]
            s.masked_fill_(torch.arange(WIDTH, device=logits.device)[None, :]
                           >= lens[a:b, None], -torch.inf)
            ids = select_candidate_block_ids(s, lens[a:b, None],
                                             TOPK_BLOCKS, BS)
            out[a:b, : ids.shape[1]] = ids
    return out


def select_jit_per_req(logits, lens, slices):
    out = torch.full((logits.shape[0], NK), -1, dtype=torch.int32, device=logits.device)
    with envs.SGLANG_OPT_DSV4_CAND_TOPK_JIT.override(True):
        for a, b in slices:
            s = logits[a:b]
            s.masked_fill_(torch.arange(WIDTH, device=logits.device)[None, :]
                           >= lens[a:b, None], -torch.inf)
            ids = select_candidate_block_ids(s, lens[a:b, None],
                                             TOPK_BLOCKS, BS)
            out[a:b, : ids.shape[1]] = ids
    return out


def select_fast(logits, lens, slices):
    out = torch.full((logits.shape[0], NK), -1, dtype=torch.int32, device=logits.device)
    publish_tile_blocks_fast(logits, lens, out, block_size=BS)
    return out


def set_equal_row(a, b):
    a = a[a >= 0]
    b = b[b >= 0]
    return a.numel() == b.numel() and bool(torch.equal(torch.sort(a).values,
                                                       torch.sort(b).values))


def correctness(logits, lens, slices):
    torch.cuda.synchronize()
    ref = select_torch(logits, lens, slices)
    jit = select_jit_per_req(logits, lens, slices)
    fast = select_fast(logits, lens, slices)
    bad_t, bad_j = [], []
    for r in range(logits.shape[0]):
        if not set_equal_row(ref[r], fast[r]):
            bad_t.append(r)
        if not set_equal_row(jit[r], fast[r]):
            bad_j.append(r)
    print(f"CORRECT both paths equal: torch_vs_fast bad={len(bad_t)} "
          f"jit_vs_fast bad={len(bad_j)}", flush=True)
    return {"torch_vs_fast_bad_rows": len(bad_t),
            "jit_vs_fast_bad_rows": len(bad_j),
            "rows": int(logits.shape[0]),
            "valid_per_row_ref": int((ref >= 0).sum(1)[0]),
            "valid_per_row_fast": int((fast >= 0).sum(1)[0])}


def time_path(fn, repeat=3):
    fn()
    torch.cuda.synchronize()
    fn()
    torch.cuda.synchronize()
    zero_stats()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        fn()
        torch.cuda.synchronize()
    st = stats()
    keys = prof.key_averages()
    cpu_self = sum(e.self_cpu_time_total for e in keys)
    dev = sum(e.device_time_total for e in keys)
    top_dev = sorted(((e.device_time_total, e.key) for e in keys
                      if e.device_time_total > 0), reverse=True)[:5]
    walls = []
    for _ in range(repeat):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        t1 = time.perf_counter()
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        walls.append({"cpu_launch_ms": (t1 - t0) * 1e3,
                      "wall_ms": (t2 - t0) * 1e3})
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    t0 = time.perf_counter()
    s.record()
    fn()
    e.record()
    t1 = time.perf_counter()
    torch.cuda.synchronize()
    return {
        "stats": st,
        "cpu_self_ms": cpu_self / 1e3,
        "device_ms": dev / 1e3,
        "device_top": [{"us": us, "kernel": k[:110]} for us, k in top_dev],
        "wall_passes": walls,
        "call_cpu_us": (t1 - t0) * 1e6,
        "call_gpu_us": s.elapsed_time(e) * 1e3,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    print("torch", torch.__version__, "device", torch.cuda.get_device_name(0),
          flush=True)
    logits, lens, slices, total = build_tile()
    assert torch.isfinite(logits).all()
    print(f"tile rows={total} width={WIDTH} block_budget={NK} requests={len(slices)}",
          flush=True)
    corr = correctness(logits, lens, slices)
    # restore the logits masked by the correctness runs (idempotent; fast path
    # ignores past-lens values), then time each path on the same tile
    res = {"tile": {"rows": total, "width": WIDTH, "block_budget": NK,
                    "requests": len(slices), "req_rows": REQ_ROWS},
           "correctness": corr, "runs": {}}
    res["runs"]["torch_per_req"] = time_path(
        lambda: select_torch(logits, lens, slices))
    print("TORCH", json.dumps(res["runs"]["torch_per_req"], indent=1), flush=True)
    res["runs"]["jit_per_req"] = time_path(
        lambda: select_jit_per_req(logits, lens, slices))
    print("JIT_PER_REQ", json.dumps(res["runs"]["jit_per_req"], indent=1), flush=True)
    res["runs"]["fast_tile"] = time_path(
        lambda: select_fast(logits, lens, slices))
    print("FAST", json.dumps(res["runs"]["fast_tile"], indent=1), flush=True)
    t = res["runs"]["torch_per_req"]
    j = res["runs"]["jit_per_req"]
    f = res["runs"]["fast_tile"]
    med = lambda r: statistics.median([w["wall_ms"] for w in r["wall_passes"]])
    res["ratio"] = {
        "wall_fast_vs_torch": med(t) / max(med(f), 1e-9),
        "wall_fast_vs_jit": med(j) / max(med(f), 1e-9),
        "cpu_fast_vs_torch": t["cpu_self_ms"] / max(f["cpu_self_ms"], 1e-9),
        "gpu_fast_vs_torch": t["device_ms"] / max(f["device_ms"], 1e-9),
    }
    print("RATIO", json.dumps(res["ratio"], indent=1), flush=True)
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(res, fh, indent=1)
        print("wrote", args.out, flush=True)
    ok = corr["torch_vs_fast_bad_rows"] == 0 and corr["jit_vs_fast_bad_rows"] == 0
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
