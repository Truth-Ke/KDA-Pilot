"""Gate 1 P2 A/B — call-site schedule_meta vs deployed default, production shape.

Production geometry (matches the report's numbers exactly):
  * 14 requests, each lens_per_request = seq_len//ratio = 8,384 (ratio 2) /
    16,768 (ratio 1); packed KV seq_kv = 117,376 / 234,752, which the entry
    pads to 117,504 / 234,752 fp32 columns -> the report's [2540, 117,504]
    1.11 GiB allocation at 2,539 rows;
  * rows from the trace's bs=14 step, sum 2,539; per-row compress_lens ramps
    to the request's lens (tail chunk), so the sampled window is 8,384 /
    16,768 = 7.1 % of the packed KV -> sparse route eligible (< 1/4, < 1/8);
  * width = max(context_lengths) = the per-request lens -> one budget tile at
    2,539 rows (the 512 MiB budget is not binding); at 15,360 rows also one tile
    (rows_per_chunk ~15.9K), output 7.2 / 14.4 GiB — the P5 allocation growth.

Arms (same process, same tensors, same tiling):
  A  deployed call, no schedule_meta
  B  P2 call site, get_mqa_logits_metadata per int8 MACA tile

Checks at 2,539 rows: logits agreement on each row's true window
[start, start+len) (exact fraction, max abs), top-k (k=64) set equality.
Perf: per-tile kernel/wall, metadata build wall, totals, logical-work
roofline vs 560 TOPS int8.  The 15,360-row point is timing-only.
"""
import json
import sys
import time

sys.path.insert(0, "/root/metax_sglang/python")
sys.path.insert(0, "/root/kda-tasks/indexer-score-stream-c550/src")

import torch

from index_logits_p2 import flat_index_logits_tiles_p2

dev = "cuda"
HEADS, K = 32, 128
REQ_ROWS = [176, 176, 178, 178, 178, 179, 179, 181, 181, 181, 181, 184, 187, 188]
BUDGET = 512 << 20
PEAK_OPS = 560e12  # C550 int8 TOPS


def scaled_rows(total):
    base = sum(REQ_ROWS)
    rows = [max(1, round(r * total / base)) for r in REQ_ROWS]
    rows[-1] += total - sum(rows)
    return rows


def build(ratio: int, rows_total: int = 2539, seed: int = 0):
    torch.manual_seed(seed)
    short = 16_768 // ratio
    lens = [short] * 14
    start_list, acc = [], 0
    for L in lens:
        start_list.append(acc)
        acc += L
    seq_kv = sum(lens)
    rows_per_req = scaled_rows(rows_total)
    clens, starts = [], []
    for r, (L, rows) in enumerate(zip(lens, rows_per_req)):
        clens.extend(L - rows + 1 + k for k in range(rows))
        starts.extend([start_list[r]] * rows)
    rows = len(clens)
    q = torch.randint(-4, 4, (rows, HEADS, K), dtype=torch.int8, device=dev)
    kv = torch.randint(-8, 8, (seq_kv, K), dtype=torch.int8, device=dev)
    scales = torch.rand(seq_kv, device=dev) * 0.9 + 0.1
    weights = torch.rand(rows, HEADS, device=dev) * 0.1
    return {
        "ratio": ratio,
        "lens_per_request": lens,
        "seq_kv": seq_kv,
        "rows": rows,
        "rows_per_req": rows_per_req,
        "q": q,
        "kv": (kv, scales),
        "weights": weights,
        "starts": torch.tensor(starts, dtype=torch.int32, device=dev),
        "lengths": torch.tensor(clens, dtype=torch.int32, device=dev),
        "starts_list": starts,
        "clens_list": clens,
        "logical_macs": sum(clens) * HEADS * K,
    }


def iter_tiles(spec, pass_meta, meta_times=None, meta_fields=None):
    return flat_index_logits_tiles_p2(
        q=spec["q"],
        kv=spec["kv"],
        weights=spec["weights"],
        starts=spec["starts"],
        lengths=spec["lengths"],
        context_lengths=spec["lens_per_request"],
        budget_bytes=BUDGET,
        width_align=4,
        pass_schedule_meta=pass_meta,
        meta_times=meta_times,
        meta_fields=meta_fields,
    )


def timed_run(spec, pass_meta, reps=3, warmup=1):
    meta_times, meta_fields = [], []
    tiles_ms, tiles_wall = [], []
    n_tiles = 0
    for rep in range(warmup + reps):
        gen = iter_tiles(spec, pass_meta, meta_times, meta_fields)
        n_tiles = 0
        while True:
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            t0 = time.perf_counter()
            try:
                tile, logits = next(gen)
            except StopIteration:
                break
            e1.record()
            t1 = time.perf_counter()
            torch.cuda.synchronize()
            if rep >= warmup:
                tiles_ms.append(e0.elapsed_time(e1))
                tiles_wall.append((t1 - t0) * 1e3)
            n_tiles += 1
            del logits
        if rep < warmup:  # drop warmup builds (incl. first-call JIT)
            meta_times.clear()
            meta_fields.clear()
    total_ms = sum(tiles_ms)
    total_wall = sum(tiles_wall)
    per_call_ms = total_ms / reps
    per_call_wall = total_wall / reps
    return {
        "tiles": n_tiles,
        "per_tile_ms": [round(v, 3) for v in tiles_ms],
        "per_call_ms": round(per_call_ms, 3),
        "per_call_wall_ms": round(per_call_wall, 3),
        "total_ms": round(total_ms, 3),
        "meta_wall_ms": [round(v * 1e3, 3) for v in meta_times],
        "meta_fields": meta_fields[:n_tiles],
        "util_pct": round(
            100.0 * 2 * spec["logical_macs"] / (per_call_ms / 1e3) / PEAK_OPS, 2
        ),
        "tflops_logical": round(
            2 * spec["logical_macs"] / (per_call_ms / 1e3) / 1e12, 1
        ),
    }


def correctness(spec, k=64):
    a = list(iter_tiles(spec, False))
    b = list(iter_tiles(spec, True))
    assert len(a) == len(b) and [t for t, _ in a] == [t for t, _ in b]
    starts, clens = spec["starts_list"], spec["clens_list"]
    total = exact = 0
    max_abs = 0.0
    topk_eq = topk_rows = 0
    nonfinite = 0
    for (tile, la), (_, lb) in zip(a, b):
        for i in range(tile.start, tile.stop):
            s, L = starts[i], clens[i]
            x, y = la[i, s : s + L], lb[i, s : s + L]
            total += L
            exact += int((x == y).sum())
            max_abs = max(max_abs, float((x - y).abs().max()))
            nonfinite += int((~torch.isfinite(y)).sum())
            ta = torch.topk(x, k).indices.sort().values
            tb = torch.topk(y, k).indices.sort().values
            topk_eq += int((ta == tb).all())
            topk_rows += 1
        del la, lb
    return {
        "rows": topk_rows,
        "exact_fraction": round(exact / total, 6),
        "max_abs": max_abs,
        "topk64_equal_rows": topk_eq,
        "topk64_rows": topk_rows,
        "nonfinite_in_B_windows": nonfinite,
    }


def one(ratio, rows_total, reps, with_correctness):
    spec = build(ratio, rows_total)
    info = {
        "seq_kv": spec["seq_kv"],
        "rows": spec["rows"],
        "rows_per_req": spec["rows_per_req"],
        "lens_per_request": spec["lens_per_request"][:3] + ["...x14"],
        "logical_Mmacs": round(spec["logical_macs"] / 1e6, 2),
        "out_GB": round(spec["rows"] * -(-spec["seq_kv"] // 256) * 256 * 4 / 2**30, 3),
    }
    if with_correctness:
        info["correctness"] = correctness(spec)
    a = timed_run(spec, False, reps=reps)
    b = timed_run(spec, True, reps=reps)
    info.update(
        {
            "A_deployed": a,
            "B_schedule_meta": b,
            "speedup_kernel": round(a["per_call_ms"] / b["per_call_ms"], 3),
            "speedup_wall": round(
                a["per_call_wall_ms"] / b["per_call_wall_ms"], 3
            ),
        }
    )
    return info


def main():
    out = {
        "prod_2539": {
            f"ratio{r}": one(r, 2539, reps=3, with_correctness=True) for r in (2, 1)
        },
        "extrap_15360": {
            f"ratio{r}": one(r, 15360, reps=2, with_correctness=False) for r in (2, 1)
        },
    }
    print(json.dumps(out, indent=1))
    with open("/root/kda-tasks/indexer-score-stream-c550/runs/gate1_p2/ab.json", "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    import os

    os.makedirs("/root/kda-tasks/indexer-score-stream-c550/runs/gate1_p2", exist_ok=True)
    main()
