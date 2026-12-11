"""P0c A/B: prefill publish block selection with mcoplib `fast_topk` (k=2048).

Three paths on one tile:
  1. torch per-request — deployed `_publish_tile_blocks` loop (env off):
     mask + `select_candidate_block_ids` (F.pad/unflatten/amax/topk).
  2. P0b tile-level — `amax8_varlen` + `topk_transform_ragged_v2` (k=block budget).
  3. fast_topk — `amax8_varlen` builds block maxima `[rows, ceil(width/8)]`,
     one `torch.ops.sgl_kernel.fast_topk` (TopK=2048 fixed) writes ids,
     then a slice-copy into the block budget. At length <= 2048 the op takes
     its naive select-all path; above it, the exact radix core.

Cases:
  - short_8k: 14 requests, rows 176-188 (2527 rows), width 8384, nblk 1048,
    block budget 1048 (all blocks selected).
  - long_128k: 1 request, 181 rows, width 131072, nblk 16384, block
    budget 2048 (k is binding; exercises the exact radix path).

Correctness compares the per-row block-id sets (order/-1 ignored). Timing:
2 warmups, profiler pass (CPU self / GPU device), 3 wall passes, and the
unit-test bandwidth accounting (score read + index write = rows*(width+2048)*4
for the fast_topk op itself).
"""
import argparse
import json
import statistics
import sys
import time

import torch

from sglang.srt.environ import envs
from sglang.kernels.ops.attention.dsv4.candidate_blocks import (
    amax8_varlen,
    select_candidate_block_ids,
)
from sglang.kernels.ops.attention.dsv4.topk import topk_transform_ragged_v2
from sglang.kernels.aot.python.sgl_kernel.top_k import fast_topk_v2

BS = 8
TOPK_BLOCKS = 2048
REQ_ROWS_8K = [176, 176, 178, 178, 178, 179, 179, 181, 181, 181, 181, 184, 187, 188]


def build(req_rows, width, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    total = sum(req_rows)
    logits = torch.randn(total, width, generator=g).float().cuda()
    lens = torch.cat([
        (width - r + 1 + torch.arange(r, dtype=torch.int32)) for r in req_rows
    ]).to("cuda")
    slices, start = [], 0
    for r in req_rows:
        slices.append((start, start + r))
        start += r
    nblk = torch.div(lens + (BS - 1), BS, rounding_mode="floor").to(torch.int32)
    budget = min(TOPK_BLOCKS, -(-int(lens.max()) // BS))
    return logits, lens, nblk, slices, total, budget


def torch_path(logits, lens, slices, budget, width):
    out = torch.full((logits.shape[0], budget), -1, dtype=torch.int32,
                     device=logits.device)
    with envs.SGLANG_OPT_DSV4_CAND_TOPK_JIT.override(False):
        for a, b in slices:
            s = logits[a:b]
            s.masked_fill_(torch.arange(width, device=logits.device)[None, :]
                           >= lens[a:b, None], -torch.inf)
            ids = select_candidate_block_ids(s, lens[a:b, None], TOPK_BLOCKS, BS)
            out[a:b, : ids.shape[1]] = ids
    return out


def p0b_path(logits, lens, budget):
    out = torch.full((logits.shape[0], budget), -1, dtype=torch.int32,
                     device=logits.device)
    width = logits.shape[1]
    nkeys = -(-width // BS)
    keys = logits.new_empty(logits.shape[0], -(-nkeys // 4) * 4)
    amax8_varlen(logits, lens, out=keys)
    nblk = torch.div(lens + (BS - 1), BS, rounding_mode="floor").to(torch.int32)
    off = torch.zeros(logits.shape[0], dtype=torch.int32, device=logits.device)
    topk_transform_ragged_v2(keys, nblk, out_offsets=off, out_indices=out)
    return out


def fast_topk_path(logits, lens, budget):
    rows, width = logits.shape
    nkeys = -(-width // BS)
    keys = logits.new_empty(rows, -(-nkeys // 4) * 4)
    amax8_varlen(logits, lens, out=keys)
    nblk = torch.div(lens + (BS - 1), BS, rounding_mode="floor").to(torch.int32)
    scratch = torch.empty((rows, TOPK_BLOCKS), dtype=torch.int32,
                          device=logits.device)
    torch.ops.sgl_kernel.fast_topk(keys, scratch, nblk, None)
    out = torch.full((rows, budget), -1, dtype=torch.int32, device=logits.device)
    out.copy_(scratch[:, :budget])
    return out


def set_equal_row(a, b):
    a = a[a >= 0]
    b = b[b >= 0]
    return a.numel() == b.numel() and bool(torch.equal(torch.sort(a).values,
                                                       torch.sort(b).values))


def value_multiset_equal(keys_row, a, b):
    """Tie-aware comparison: selected block-max values must match as a
    multiset even when a boundary tie picks different block ids."""
    a = a[a >= 0].to(torch.int64)
    b = b[b >= 0].to(torch.int64)
    va = torch.sort(keys_row[a]).values
    vb = torch.sort(keys_row[b]).values
    return va.numel() == vb.numel() and bool(torch.equal(va, vb))


def correctness(name, logits, lens, nblk, slices, budget):
    torch.cuda.synchronize()
    width = logits.shape[1]
    nkeys = -(-width // BS)
    keys = logits.new_empty(logits.shape[0], -(-nkeys // 4) * 4)
    amax8_varlen(logits, lens, out=keys)
    ref = torch_path(logits, lens, slices, budget, width)
    p0b = p0b_path(logits, lens, budget)
    fast = fast_topk_path(logits, lens, budget)
    bad_p, bad_f, tie_p, tie_f, detail = [], [], 0, 0, None
    for r in range(logits.shape[0]):
        eq_p = set_equal_row(ref[r], p0b[r])
        eq_f = set_equal_row(ref[r], fast[r])
        if not eq_p:
            if value_multiset_equal(keys[r], ref[r], p0b[r]):
                tie_p += 1
            else:
                bad_p.append(r)
        if not eq_f:
            if value_multiset_equal(keys[r], ref[r], fast[r]):
                tie_f += 1
            else:
                bad_f.append(r)
                if detail is None:
                    sa = set(ref[r][ref[r] >= 0].tolist())
                    sb = set(fast[r][fast[r] >= 0].tolist())
                    only_ref = sorted(sa - sb)[:4]
                    only_fast = sorted(sb - sa)[:4]
                    detail = {"row": r, "only_ref": only_ref, "only_fast": only_fast,
                              "ref_vals": [float(keys[r, i]) for i in only_ref],
                              "fast_vals": [float(keys[r, i]) for i in only_fast]}
    newest = ((lens - 1) // BS).to(torch.int64)
    newest_ok = all(bool((fast[r] == newest[r]).any()) for r in range(logits.shape[0]))
    print(f"CORRECT {name}: p0b_bad={len(bad_p)} (tie-only {tie_p}) "
          f"fast_bad={len(bad_f)} (tie-only {tie_f}) rows={logits.shape[0]} "
          f"newest_in_fast={newest_ok} detail={detail}", flush=True)
    return {"p0b_bad_rows": len(bad_p), "fast_bad_rows": len(bad_f),
            "p0b_tie_only_rows": tie_p, "fast_tie_only_rows": tie_f,
            "rows": int(logits.shape[0]), "newest_in_fast": newest_ok,
            "detail": detail, "valid_row0": int((ref[0] >= 0).sum())}


def time_path(fn, repeat=3):
    fn(); torch.cuda.synchronize()
    fn(); torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        fn(); torch.cuda.synchronize()
    keys = prof.key_averages()
    cpu_self = sum(e.self_cpu_time_total for e in keys)
    dev = sum(e.device_time_total for e in keys)
    top = sorted(((e.device_time_total, e.key) for e in keys
                  if e.device_time_total > 0), reverse=True)[:6]
    walls = []
    for _ in range(repeat):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        fn(); t1 = time.perf_counter(); torch.cuda.synchronize()
        walls.append({"cpu_launch_ms": (t1 - t0) * 1e3,
                      "wall_ms": (time.perf_counter() - t0) * 1e3})
    return {"cpu_self_ms": cpu_self / 1e3, "device_ms": dev / 1e3,
            "device_top": [{"us": us, "kernel": k[:110]} for us, k in top],
            "wall_passes": walls}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    ap.add_argument("--case", choices=["short", "long", "both"], default="both")
    args = ap.parse_args()
    print("torch", torch.__version__, "device", torch.cuda.get_device_name(0),
          flush=True)
    res = {"runs": {}, "correctness": {}}
    cases = [
        ("short_8k", REQ_ROWS_8K, 8384),
        ("long_128k", [181], 131072),
    ]
    if args.case == "short":
        cases = cases[:1]
    elif args.case == "long":
        cases = cases[1:]
    for name, req_rows, width in cases:
        logits, lens, nblk, slices, total, budget = build(req_rows, width)
        print(f"CASE {name} rows={total} width={width} nblk_max={int(nblk.max())} "
              f"budget={budget}", flush=True)
        corr = correctness(name, logits, lens, nblk, slices, budget)
        res["correctness"][name] = corr
        assert corr["p0b_bad_rows"] == 0 and corr["fast_bad_rows"] == 0
        r = {}
        r["torch"] = time_path(lambda: torch_path(logits, lens, slices, budget, width))
        print(f"{name} TORCH", json.dumps(r["torch"], indent=1), flush=True)
        r["p0b"] = time_path(lambda: p0b_path(logits, lens, budget))
        print(f"{name} P0B", json.dumps(r["p0b"], indent=1), flush=True)
        r["fast_topk"] = time_path(lambda: fast_topk_path(logits, lens, budget))
        print(f"{name} FAST", json.dumps(r["fast_topk"], indent=1), flush=True)
        med = lambda x: statistics.median([w["wall_ms"] for w in x["wall_passes"]])
        # fast_topk op-only device time + unit-test bandwidth accounting
        # (the op's "score" is the block-max keys, not the full logits)
        op_dev = 0.0
        for e in r["fast_topk"]["device_top"]:
            if "topk" in e["kernel"].lower():
                op_dev = max(op_dev, e["us"])
        nkeys = -(-width // BS)
        bytes_op = total * (nkeys + TOPK_BLOCKS) * 4
        r["fast_topk"]["op_device_us"] = op_dev
        r["fast_topk"]["op_gbps"] = (bytes_op / 1e9) / max(op_dev * 1e-6, 1e-12)
        r["fast_topk"]["op_bytes_mb"] = bytes_op / 1e6
        r["ratios"] = {
            "wall_fast_vs_torch": med(r["torch"]) / max(med(r["fast_topk"]), 1e-9),
            "wall_fast_vs_p0b": med(r["p0b"]) / max(med(r["fast_topk"]), 1e-9),
            "cpu_fast_vs_torch": r["torch"]["cpu_self_ms"] / max(r["fast_topk"]["cpu_self_ms"], 1e-9),
            "gpu_fast_vs_torch": r["torch"]["device_ms"] / max(r["fast_topk"]["device_ms"], 1e-9),
        }
        print(f"{name} RATIO", json.dumps(r["ratios"], indent=1), flush=True)
        res["runs"][name] = r
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(res, fh, indent=1)
        print("wrote", args.out, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
