"""Identify int8_mqa_logits output column space.

Injection: q=1 (int8), weights=1 (fp32), kv[c,0]=c+1, kv rest 0, scales=1.
Then a computed output cell at (row i, column j) equals 32*(scored_kv_col+1)
(32 heads, each dot = kv[c,0]).  Dividing by 32 recovers the KV column that
was scored at (i, j):
  - if output is global-column  : value(i, j) = j + 1   -> recovered = j
  - if output is request-relative: value(i, j) = start_i + j + 1

Two requests: rows 0-3 start 0 (lens 10..13), rows 4-7 start 100 (lens 10..13).
The probe prints, per row, the recovered scored-column at j=0,1,2, the first
columns' raw values, plus the shape/stride and the sparse-route metadata.
"""
import json

import torch
import deep_gemm

dev = "cuda"


def main():
    m, h, k, n = 8, 32, 128, 200
    q = torch.ones((m, h, k), dtype=torch.int8, device=dev)
    kv = torch.zeros((n, k), dtype=torch.int8, device=dev)
    kv[:, 0] = torch.arange(1, n + 1, dtype=torch.int8, device=dev)
    scales = torch.ones(n, device=dev)
    weights = torch.ones(m, h, device=dev)

    lens_list = [10, 11, 12, 13, 10, 11, 12, 13]
    starts_list = [0, 0, 0, 0, 100, 100, 100, 100]
    ks = torch.tensor(starts_list, dtype=torch.int32, device=dev)
    lens = torch.tensor(lens_list, dtype=torch.int32, device=dev)
    ke = ks + lens

    base = deep_gemm.int8_mqa_logits(
        q, (kv, scales), weights, ks, ke, clean_logits=False
    )
    meta = deep_gemm.get_mqa_logits_metadata(ks, ke, n, h)
    sp = deep_gemm.int8_mqa_logits(
        q, (kv, scales), weights, ks, ke, clean_logits=False, schedule_meta=meta
    )

    def recover(logits):
        rec = (logits.float() / 32.0 - 1.0).round().to(torch.int64)
        rows = []
        for i in range(m):
            rows.append(
                {
                    "row": i,
                    "start": starts_list[i],
                    "len": lens_list[i],
                    "rec_j0_2": rec[i, :3].tolist(),
                    "rec_at_len-1": int(rec[i, lens_list[i] - 1]),
                    "rec_at_start": int(rec[i, starts_list[i]])
                    if starts_list[i] < logits.shape[1]
                    else None,
                    "rec_at_start+len-1": int(rec[i, starts_list[i] + lens_list[i] - 1])
                    if starts_list[i] + lens_list[i] - 1 < logits.shape[1]
                    else None,
                }
            )
        return rows

    out = {
        "base": {
            "shape": list(base.shape),
            "stride": list(base.stride()),
            "recover": recover(base),
        },
        "sparse": {
            "shape": list(sp.shape),
            "stride": list(sp.stride()),
            "meta": [meta.sparse_qgroup, meta.sparse_max_window,
                     meta.skip_window, meta.skip_clean],
            "recover": recover(sp),
        },
    }
    # Route agreement on columns [0, len) and on [start, start+len).
    diffs = []
    for i in range(m):
        s, L = starts_list[i], lens_list[i]
        a_rel = base[i, :L]
        b_rel = sp[i, :L]
        a_glb = base[i, s : s + L]
        b_glb = sp[i, s : s + L]
        diffs.append(
            {
                "row": i,
                "rel_exact": float((a_rel == b_rel).float().mean()),
                "rel_absmax": float((a_rel - b_rel).abs().max()),
                "glb_exact": float((a_glb == b_glb).float().mean()),
                "glb_absmax": float((a_glb - b_glb).abs().max()),
            }
        )
    out["route_diff"] = diffs
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
