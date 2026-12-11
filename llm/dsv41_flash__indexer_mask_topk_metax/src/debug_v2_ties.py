"""Diagnose the v1/v2 value-multiset mismatch on tie-heavy and NaN inputs.

For each case: torch-reference top-k values (masked_fill + topk) vs the AOT v1
and the JIT v2 selected values, plus duplicate-position counts in each raw
output.  This tells us whether v1 or v2 (or neither) is a valid exact top-k.
"""
import json
import os

os.environ["MX_OPT_TOPK_TRANSFORM"] = "1"
os.environ["SGLANG_OPT_DSV4_TOKEN_TOPK_V2"] = "1"

import torch

from types import SimpleNamespace

from sglang.srt.layers.attention.dsv4.v41_indexer.dense_blocks import (
    _token_topk_transform,
)

PAGE = 64
TOPK = 512
dev = torch.device("cuda:0")


def run(scores, lens, page_table, flag, raw_mode=True):
    os.environ["SGLANG_OPT_DSV4_TOKEN_TOPK_V2"] = flag
    rows = scores.shape[0]
    out = torch.full((rows, TOPK), -7, dtype=torch.int32, device=dev)
    raw = torch.full_like(out, -7) if raw_mode else None
    meta = SimpleNamespace(page_table=page_table, compressed_page_size=PAGE)
    _token_topk_transform(scores, lens, meta, out, raw)
    torch.cuda.synchronize()
    return out, raw


def vals(scores, raw):
    reach = raw >= 0
    cols = raw.clamp(0, scores.shape[1] - 1).to(torch.int64)
    v = torch.gather(scores, 1, cols)
    v = torch.where(reach, v, torch.full_like(v, -float("inf")))
    return torch.nan_to_num(torch.sort(v, 1).values, nan=float("inf"))


def ref_vals(scores, lens, k=TOPK + 1):
    cols = torch.arange(scores.shape[1], device=dev)
    s = scores.masked_fill(cols[None, :] >= lens[:, None], -float("inf"))
    top = torch.sort(s.topk(k, dim=-1, sorted=False).values, 1).values
    return (torch.nan_to_num(top[:, -TOPK:], nan=float("inf")),
            torch.nan_to_num(top[:, :-1], nan=float("inf")))


def dups(raw):
    r = raw.clamp(0, 10**9)
    eq = r[:, :, None] == r[:, None, :]
    diag = torch.eye(r.shape[1], dtype=torch.bool, device=r.device)[None]
    return int(((eq & ~diag) & (r[:, :, None] >= 0)).any(-1).sum())


def case(name, rows, width, lens_list, kind, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    if kind == "quant":
        s = torch.randint(-128, 128, (rows, width), generator=g).float()
    elif kind == "normal":
        s = torch.randn((rows, width), generator=g)
    elif kind == "nan":
        s = torch.randn((rows, width), generator=g)
        s[:, ::997] = float("nan")
    s = s.to(dev)
    lens = torch.tensor(lens_list, dtype=torch.int64, device=dev)
    pages = (width + PAGE - 1) // PAGE
    perm = torch.randperm(pages, generator=g).to(torch.int32)
    page_table = perm.unsqueeze(0).expand(rows, -1).contiguous().to(dev)
    out_v1, raw_v1 = run(s, lens, page_table, "0")
    out_v2, raw_v2 = run(s, lens, page_table, "1")
    ref, kth_next = ref_vals(s, lens)
    v1 = vals(s, raw_v1)
    v2 = vals(s, raw_v2)
    rec = {
        "name": name, "kind": kind, "rows": rows, "width": width,
        "ref_eq_v1_rows": int((ref == v1).all(1).sum()),
        "ref_eq_v2_rows": int((ref == v2).all(1).sum()),
        "v1_eq_v2_rows": int((v1 == v2).all(1).sum()),
        "dups_v1": dups(raw_v1), "dups_v2": dups(raw_v2),
        # Rows where the 512th and 513th values tie (arbitrary pick allowed).
        "boundary_tied_rows": int((kth_next == ref[:, -1:]).any(1).sum()),
    }
    # First failing row detail.
    bad = (ref != v1).any(1).nonzero().flatten()
    if len(bad):
        r = int(bad[0])
        rec["first_bad_row"] = {
            "row": r,
            "ref_lo": ref[r, 0].item(), "ref_hi": ref[r, -1].item(),
            "v1_lo": v1[r, 0].item(), "v1_hi": v1[r, -1].item(),
            "v2_lo": v2[r, 0].item(), "v2_hi": v2[r, -1].item(),
            "ref_uniq": int(torch.unique(ref[r]).numel()),
        }
    print(rec, flush=True)
    del s
    torch.cuda.empty_cache()
    return rec


def main():
    out = {"cases": []}
    out["cases"].append(case("quant_60x131072", 60, 131072,
                             [131072] * 60, "quant", 20))
    out["cases"].append(case("quant_60x8192", 60, 8192, [8192] * 60,
                             "quant", 19))
    out["cases"].append(case("normal_60x131072", 60, 131072,
                             [131072] * 60, "normal", 16))
    out["cases"].append(case("nan_8x8192", 8, 8192, [8192] * 8, "nan", 21))
    json.dump(out, open("runs/run_dev_stopwindow/debug_v2_ties.json", "w"),
              indent=2, default=str)


if __name__ == "__main__":
    main()
