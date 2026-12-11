"""Probe the installed torch.ops.sgl_kernel.fast_topk contract.

Checks: op exists; score fp32 [B,W] stride(1)==1, indices contiguous [B,2048]
int32, lengths int32 [B], row_starts=None.  Verifies output completeness
(no unwritten slots), -1 padding for length<=2048, and set equality vs
torch.topk on both the naive (len<=2048) and radix (len>2048) branches.
"""
import json
import os

import torch

import mcoplib.sgl_kernel  # noqa: F401  registers torch.ops.sgl_kernel

TOPK = 2048
dev = torch.device("cuda:0")


def main():
    out = {"op_exists": False, "cases": []}
    try:
        op = torch.ops.sgl_kernel.fast_topk
    except AttributeError as exc:
        out["error"] = str(exc)
        print(json.dumps(out))
        return
    out["op_exists"] = True
    out["schema"] = str(op._schemas)
    out["has_topk_transform_v1"] = hasattr(torch.ops.sgl_kernel, "topk_transform_v1")
    for rows, width, lens_value, seed in (
        (4, 8192, 8192, 1),          # naive branch (length 1024 <= 2048)
        (4, 8192, 100, 2),           # underfill -> -1 padding
        (4, 16376, 16376, 3),        # radix branch (length 2047)
        (60, 1_000_448, 131072, 4),  # radix branch, captured width
        (60, 1_000_448, 16376, 5),   # radix branch, production-ish
    ):
        g = torch.Generator(device="cpu").manual_seed(seed)
        scores = torch.randn((rows, width), generator=g).to(dev)
        lengths = torch.full((rows,), lens_value, dtype=torch.int32, device=dev)
        ids = torch.full((rows, TOPK), -7, dtype=torch.int32, device=dev)
        op(scores, ids, lengths, None)
        torch.cuda.synchronize()
        ref = scores.topk(TOPK, dim=-1, sorted=False).indices
        # torch topk over the full row; fast_topk must rank within `length`.
        mask = torch.arange(width, device=dev)[None, :] < lengths[:, None].long()
        masked = scores.masked_fill(~mask, -float("inf"))
        ref_ids = masked.topk(TOPK, dim=-1, sorted=False).indices.to(torch.int32)
        ref_vals = torch.sort(torch.gather(masked, 1, ref_ids.long()), 1).values
        ids_clamped = ids.clamp(min=0).long()
        vals = torch.gather(masked, 1, ids_clamped)
        vals = torch.where(ids >= 0, vals, torch.full_like(vals, -float("inf")))
        vals = torch.sort(vals, 1).values
        rec = {
            "rows": rows, "width": width, "lens": lens_value,
            "branch": "naive" if lens_value <= TOPK else "radix",
            "unwritten_slots": int((ids == -7).sum()),
            "neg1": int((ids < 0).sum()),
            "ids_sorted_equal": bool(torch.equal(
                torch.sort(ids, 1).values, torch.sort(ref_ids, 1).values)),
            "value_multiset_equal": bool(torch.equal(ref_vals, vals)),
            "max_id_lt_width": int(ids.max()) < width,
        }
        out["cases"].append(rec)
        print(rec, flush=True)
        del scores
        torch.cuda.empty_cache()
    json.dump(out, open("runs/run_dev_stopwindow/probe_fast_topk.json", "w"),
              indent=2, default=str)
    print(json.dumps({"op_exists": out["op_exists"]}))


if __name__ == "__main__":
    main()
