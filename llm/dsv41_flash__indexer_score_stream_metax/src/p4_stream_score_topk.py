"""P4 Gate 1 microbenchmark — score+top-k streaming fusion vs the deployed two-stage.

Run ONLY outside coordinator e2e windows, on GPU5 behind scripts/gpu5_gate.sh.

Measures, at the production geometry (14 requests x 8,384/16,768 compressed;
2,539 rows and the 15,360-row extrapolation):
  1. baseline A: DeepGEMM int8_mqa_logits (same tiling as the deployed call)
  2. baseline B: topk_transform_ragged_v2 (k=512) on A's logits
  3. triton score-only: from-source int8 MQA over the same windows, writing
     the same logical logits traffic (window-relative columns)
  4. triton fused: same score loop, per-row coarse histogram instead of the
     logits store (tl.histogram on the fp32-ordered key's top bits)

Correctness: triton score-only vs DeepGEMM on the visible windows (tolerance;
DeepGEMM's epilogue uses a TF32 quad reduce), and the fused histogram vs a
torch histogram of the triton score-only output under the same bin mapping.

This is a microbenchmark, not a production candidate. It reports the
replacement penalty and the histogram overhead; the e2e ceiling is in
docs/gate0_p4.md.

Usage: python p4_stream_score_topk.py --ratio 2 --rows 2539 [--check]
"""
import argparse
import json
import sys

sys.path.insert(0, "/root/metax_sglang/python")

import torch
import triton
import triton.language as tl

import deep_gemm
from sglang.kernels.ops.attention.dsv4.topk import topk_transform_ragged_v2

DEV = "cuda"
H, K = 32, 128
REQ_ROWS = [176, 176, 178, 178, 178, 179, 179, 181, 181, 181, 181, 184, 187, 188]
BUDGET = 512 << 20
PEAK_OPS = 560e12
BW = 1558e9
TOPK = 512


def scaled_rows(total):
    base = sum(REQ_ROWS)
    rows = [max(1, round(r * total / base)) for r in REQ_ROWS]
    rows[-1] += total - sum(rows)
    return rows


def build(ratio, rows_total, seed=0):
    torch.manual_seed(seed)
    short = 16_768 // ratio
    lens = [short] * 14
    starts_l, acc = [], 0
    for L in lens:
        starts_l.append(acc)
        acc += L
    seq_kv = acc
    rows_per_req = scaled_rows(rows_total)
    clens, starts = [], []
    for r, (L, nr) in enumerate(zip(lens, rows_per_req)):
        clens.extend(L - nr + 1 + k for k in range(nr))
        starts.extend([starts_l[r]] * nr)
    rows = len(clens)
    q = torch.randint(-4, 4, (rows, H, K), dtype=torch.int8, device=DEV)
    kv = torch.randint(-8, 8, (seq_kv, K), dtype=torch.int8, device=DEV)
    scales = torch.rand(seq_kv, device=DEV) * 0.9 + 0.1
    weights = torch.rand(rows, H, device=DEV) * 0.1
    return {
        "ratio": ratio,
        "q": q,
        "kv": (kv, scales),
        "weights": weights,
        "starts": torch.tensor(starts, dtype=torch.int32, device=DEV),
        "lengths": torch.tensor(clens, dtype=torch.int32, device=DEV),
        "rows": rows,
        "seq_kv": seq_kv,
        "lens_per_request": lens,
        "rows_per_req": rows_per_req,
    }


@triton.jit
def _score_block(
    Q, KV, SC, W, OUT,
    starts, lens, block_row0, block_req_start, block_rows,
    seq_kv, win_max,
    stride_or,
    BM: tl.constexpr, BK: tl.constexpr, H: tl.constexpr, K: tl.constexpr,
    NBINS: tl.constexpr, LOG_BINS: tl.constexpr,
    FUSED: tl.constexpr,
):
    pid = tl.program_id(0)
    row0 = tl.load(block_row0 + pid)
    req_start = tl.load(block_req_start + pid)
    nrows = tl.load(block_rows + pid)
    rows = row0 + tl.arange(0, BM)
    rmask = tl.arange(0, BM) < nrows
    ln = tl.load(lens + rows, mask=rmask, other=0)
    hist = tl.zeros((BM, NBINS), tl.int32)
    max_len = tl.max(ln)
    n_tiles = (max_len + BK - 1) // BK
    for t in range(0, n_tiles):
        cols = req_start + t * BK + tl.arange(0, BK)
        cmask = t * BK + tl.arange(0, BK) < max_len
        kt = tl.load(
            KV + cols[:, None] * K + tl.arange(0, K)[None, :],
            mask=cmask[:, None], other=0,
        )
        acc = tl.zeros((BM, BK), tl.float32)
        for h in range(0, H):
            qh = tl.load(
                Q + rows[:, None] * (H * K) + h * K + tl.arange(0, K)[None, :],
                mask=rmask[:, None], other=0,
            )
            s = tl.dot(qh, tl.trans(kt))  # [BM, BK] int32
            wh = tl.load(W + rows * H + h, mask=rmask, other=0.0)
            acc += wh[:, None] * s.to(tl.float32)
        sc = tl.load(SC + cols, mask=cmask, other=1.0)
        acc *= sc[None, :]
        valid = cmask[None, :] & (t * BK + tl.arange(0, BK)[None, :] < ln[:, None])
        if FUSED:
            key = tl.where(
                acc >= 0,
                acc.to(tl.int32, bitcast=True),
                ~acc.to(tl.int32, bitcast=True),
            )
            b = (key >> (32 - LOG_BINS)) & (NBINS - 1)
            enc = tl.arange(0, BM)[:, None] * NBINS + b
            enc1 = tl.reshape(enc, (BM * BK,))
            m1 = tl.reshape(valid & rmask[:, None], (BM * BK,))
            h1 = tl.histogram(enc1, BM * NBINS, mask=m1)
            hist += tl.reshape(h1, (BM, NBINS))
        else:
            off = cols[None, :] - req_start
            tl.store(
                OUT + rows[:, None] * stride_or + off,
                acc, mask=valid & rmask[:, None],
            )
    if FUSED:
        tl.store(
            OUT + rows[:, None] * NBINS + tl.arange(0, NBINS)[None, :],
            hist, mask=rmask[:, None],
        )


def make_blocks(spec, BM):
    row0, req_start, nrows = [], [], []
    r = 0
    acc = 0
    for L, nr in zip(spec["lens_per_request"], spec["rows_per_req"]):
        s = 0
        while s < nr:
            n = min(BM, nr - s)
            row0.append(r + s)
            req_start.append(acc)
            nrows.append(n)
            s += BM
        r += nr
        acc += L
    return (
        torch.tensor(row0, dtype=torch.int32, device=DEV),
        torch.tensor(req_start, dtype=torch.int32, device=DEV),
        torch.tensor(nrows, dtype=torch.int32, device=DEV),
    )


def deployed_score_tiles(spec):
    """The deployed tiling: width = max(lens_per_request); rows per 512 MiB chunk."""
    from sglang.srt.layers.attention.mqa_logits_utils import mqa_logits_row_bytes

    width = int(max(spec["lens_per_request"]))
    rb = mqa_logits_row_bytes(width)
    rpc = max(4, (BUDGET // rb) // 4 * 4)
    tiles = []
    for off in range(0, spec["rows"], rpc):
        tiles.append((slice(off, min(off + rpc, spec["rows"])), rpc))
    return tiles


def time_events(fn, reps=3, warmup=1):
    times = []
    for i in range(warmup + reps):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        if i >= warmup:
            times.append(e0.elapsed_time(e1))
    return times


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ratio", type=int, default=2, choices=[1, 2])
    ap.add_argument("--rows", type=int, default=2539)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--BM", type=int, default=16)
    ap.add_argument("--BK", type=int, default=64)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    spec = build(args.ratio, args.rows)
    q, (kv, scales), w = spec["q"], spec["kv"], spec["weights"]
    rows, seq_kv = spec["rows"], spec["seq_kv"]
    win_max = max(spec["lens_per_request"])
    starts, lengths = spec["starts"], spec["lengths"]

    def deepgemm_score():
        outs = []
        for tile, _ in deployed_score_tiles(spec):
            outs.append(
                deep_gemm.int8_mqa_logits(
                    q[tile], (kv, scales), w[tile],
                    starts[tile], starts[tile] + lengths[tile],
                    clean_logits=False,
                )
            )
        return outs

    def topk_consume(logits):
        out = torch.full((rows, TOPK), -1, dtype=torch.int32, device=DEV)
        for (tile, _), lg in zip(deployed_score_tiles(spec), logits):
            topk_transform_ragged_v2(
                lg, lengths[tile],
                row_starts=starts[tile],
                out_offsets=starts[tile],
                out_indices=out[tile],
            )
        return out

    block_row0, block_start, block_rows = make_blocks(spec, args.BM)
    n_blocks = block_row0.numel()
    out_score = torch.empty((rows, win_max), dtype=torch.float32, device=DEV)
    NBINS, LOG_BINS = 128, 7
    out_hist = torch.zeros((rows, NBINS), dtype=torch.int32, device=DEV)

    def triton_score():
        _score_block[(n_blocks,)](
            q, kv, scales, w, out_score,
            starts, lengths, block_row0, block_start, block_rows,
            seq_kv, win_max, out_score.stride(0),
            BM=args.BM, BK=args.BK, H=H, K=K, NBINS=NBINS, LOG_BINS=LOG_BINS,
            FUSED=False, num_warps=4,
        )

    def triton_fused():
        _score_block[(n_blocks,)](
            q, kv, scales, w, out_hist,
            starts, lengths, block_row0, block_start, block_rows,
            seq_kv, win_max, out_hist.stride(0),
            BM=args.BM, BK=args.BK, H=H, K=K, NBINS=NBINS, LOG_BINS=LOG_BINS,
            FUSED=True, num_warps=4,
        )

    t_deep = time_events(deepgemm_score, args.reps)
    logits = deepgemm_score()
    t_topk = time_events(lambda: topk_consume(logits), args.reps)
    t_score = time_events(triton_score, args.reps)
    t_fused = time_events(triton_fused, args.reps)

    logical_elems = sum(int(x) for x in lengths.cpu().tolist())
    logits_bytes = logical_elems * 4
    traffic_s = 2 * logits_bytes / BW
    result = {
        "ratio": args.ratio,
        "rows": rows,
        "seq_kv": seq_kv,
        "BM": args.BM,
        "BK": args.BK,
        "deepgemm_ms": [round(x, 3) for x in t_deep],
        "topk_ms": [round(x, 3) for x in t_topk],
        "triton_score_ms": [round(x, 3) for x in t_score],
        "triton_fused_ms": [round(x, 3) for x in t_fused],
        "logits_write_read_ms_model": round(traffic_s * 1e3, 3),
        "score_util_pct_deepgemm_min": round(
            100 * 2 * logical_elems * H * K / (min(t_deep) / 1e3) / PEAK_OPS, 2
        ),
        "triton_score_vs_deepgemm": round(min(t_score) / min(t_deep), 3),
        "fused_vs_score_plus_topk": round(
            min(t_fused) / (min(t_deep) + min(t_topk)), 3
        ),
    }

    if args.check:
        # Compare triton score-only against DeepGEMM on a row sample; compare
        # the fused histogram against bincount of the triton score output.
        tiles = deployed_score_tiles(spec)
        sample = min(rows, 256)
        worst = 0.0
        tile_bounds = []
        for tile, _ in tiles:
            tile_bounds.append((tile.start, tile.stop))
        for i in range(sample):
            s, L = int(starts[i]), int(lengths[i])
            ref = None
            for (a, b), lg in zip(tile_bounds, logits):
                if a <= i < b:
                    ref = lg[i - a, s : s + L]
                    break
            got = out_score[i, :L]
            worst = max(worst, float((ref - got).abs().max()))
        bins_ref = torch.zeros((sample, NBINS), dtype=torch.int32, device=DEV)
        for i in range(sample):
            L = int(lengths[i])
            v = out_score[i, :L]
            key = torch.where(v >= 0, v.view(torch.int32), ~v.view(torch.int32))
            b = (key >> (32 - LOG_BINS)) & (NBINS - 1)
            bins_ref[i] = torch.bincount(b.long(), minlength=NBINS).to(torch.int32)
        hist_err = int((out_hist[:sample] != bins_ref).sum())
        result["check"] = {
            "rows_checked": sample,
            "score_max_abs_vs_deepgemm": worst,
            "hist_bin_mismatches": hist_err,
        }

    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
