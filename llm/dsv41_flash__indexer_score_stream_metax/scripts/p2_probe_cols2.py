"""Compact column-space diagnostic for int8_mqa_logits.

Injection q=1,w=1,kv[c,0]=c+1 => recovered(i,c) = index of the kv column the
cell was computed against.  Per row we count over the FULL width:
  n_global  : cells with recovered == c            (global column space)
  n_rel     : cells with recovered == start + c    (request-relative space)
Calls: one request start=0; one request start=100; two requests (0,100), both
default route; two requests with schedule_meta (sparse).
"""
import json

import torch
import deep_gemm

dev = "cuda"


def call(starts, lens, meta=None):
    m, n = len(lens), 200
    q = torch.ones((m, 32, 128), dtype=torch.int8, device=dev)
    kv = torch.zeros((n, 128), dtype=torch.int8, device=dev)
    kv[:, 0] = torch.arange(1, n + 1, dtype=torch.int8, device=dev)
    scales = torch.ones(n, device=dev)
    weights = torch.ones(m, 32, device=dev)
    ks = torch.tensor(starts, dtype=torch.int32, device=dev)
    ln = torch.tensor(lens, dtype=torch.int32, device=dev)
    out = deep_gemm.int8_mqa_logits(
        q, (kv, scales), weights, ks, ln + ks, clean_logits=False, schedule_meta=meta
    )
    rec = (out.float() / 32.0 - 1.0).round().to(torch.int64)
    cols = torch.arange(out.shape[1], device=dev, dtype=torch.int64)
    rows = []
    for i in range(m):
        n_global = int((rec[i] == cols).sum())
        n_rel = int((rec[i] == starts[i] + cols).sum())
        rows.append(
            {
                "start": starts[i],
                "len": lens[i],
                "n_global": n_global,
                "n_rel": n_rel,
                "rec[0:6]": rec[i, :6].tolist(),
                "rec[100:106]": rec[i, 100:106].tolist() if out.shape[1] > 105 else None,
            }
        )
    return {
        "shape": list(out.shape),
        "stride": list(out.stride()),
        "ptr": hex(out.data_ptr()),
        "rows": rows,
    }


def main():
    out = {}
    out["A_one_start0"] = call([0, 0, 0, 0], [10, 11, 12, 13])
    out["B_one_start100"] = call([100, 100, 100, 100], [10, 11, 12, 13])
    out["C_two_nometa"] = call([0, 0, 0, 0, 100, 100, 100, 100],
                               [10, 11, 12, 13, 10, 11, 12, 13])
    ks = torch.tensor([0, 0, 0, 0, 100, 100, 100, 100], dtype=torch.int32, device=dev)
    ke = ks + torch.tensor([10, 11, 12, 13, 10, 11, 12, 13], dtype=torch.int32, device=dev)
    meta = deep_gemm.get_mqa_logits_metadata(ks, ke, 200, 32)
    out["D_two_meta"] = call([0, 0, 0, 0, 100, 100, 100, 100],
                             [10, 11, 12, 13, 10, 11, 12, 13], meta)
    out["D_meta_fields"] = [meta.sparse_qgroup, meta.sparse_max_window,
                            meta.skip_window, meta.skip_clean]
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
