"""Disambiguate int8_mqa_logits output column space with one-request calls.

Injection: q=1, weights=1, kv[c,0]=c+1, rest 0, scales=1 -> recovered value
at a computed cell = scored kv column.  Three calls:
  A: 4 rows, one request, start=0,   lens 10..13
  B: 4 rows, one request, start=100, lens 10..13
  C: two requests (start 0 rows 0-3, start 100 rows 4-7)
For each call and row: data_ptr, shape, stride, and the recovered columns at
positions 0..13 and 100..112; counts of cells whose recovered value equals
the column (global semantics: value(j)=j) vs equals start+j (relative).
"""
import json

import torch
import deep_gemm

dev = "cuda"


def make(m, n=200):
    q = torch.ones((m, 32, 128), dtype=torch.int8, device=dev)
    kv = torch.zeros((n, 128), dtype=torch.int8, device=dev)
    kv[:, 0] = torch.arange(1, n + 1, dtype=torch.int8, device=dev)
    scales = torch.ones(n, device=dev)
    weights = torch.ones(m, 32, device=dev)
    return q, kv, scales, weights


def probe(tag, starts, lens, meta=None):
    m = len(lens)
    q, kv, scales, weights = make(m)
    ks = torch.tensor(starts, dtype=torch.int32, device=dev)
    ln = torch.tensor(lens, dtype=torch.int32, device=dev)
    ke = ks + ln
    out = deep_gemm.int8_mqa_logits(
        q, (kv, scales), weights, ks, ke, clean_logits=False, schedule_meta=meta
    )
    rec = (out.float() / 32.0 - 1.0).round().to(torch.int64)
    rows = []
    for i in range(m):
        pos = list(range(14)) + list(range(95, 115))
        vals = {str(j): int(rec[i, j]) for j in pos if j < out.shape[1]}
        glob = int(((rec[i, : lens[i]] == torch.arange(lens[i], device=dev).to(torch.int64))).sum())
        rel = int(((rec[i, : lens[i]] == (starts[i] + torch.arange(lens[i], device=dev)).to(torch.int64))).sum())
        rows.append(
            {
                "row": i,
                "start": starts[i],
                "len": lens[i],
                "recovered": vals,
                "n_col_global_match_first_len": glob,
                "n_start_plus_col_match_first_len": rel,
                "global_match_at_j100": int(rec[i, 100]) if out.shape[1] > 100 else None,
            }
        )
    return {
        "tag": tag,
        "shape": list(out.shape),
        "stride": list(out.stride()),
        "ptr": out.data_ptr(),
        "rows": rows,
    }


def main():
    a = probe("A_one_req_start0", [0, 0, 0, 0], [10, 11, 12, 13])
    b = probe("B_one_req_start100", [100, 100, 100, 100], [10, 11, 12, 13])
    ks = torch.tensor([0, 0, 0, 0, 100, 100, 100, 100], dtype=torch.int32, device=dev)
    ln = torch.tensor([10, 11, 12, 13, 10, 11, 12, 13], dtype=torch.int32, device=dev)
    meta = deep_gemm.get_mqa_logits_metadata(ks, ln + ks, 200, 32)
    c = probe("C_two_req", [0, 0, 0, 0, 100, 100, 100, 100],
              [10, 11, 12, 13, 10, 11, 12, 13], meta=meta)
    c["meta"] = [meta.sparse_qgroup, meta.sparse_max_window]
    print(json.dumps([a, b, c], indent=1))


if __name__ == "__main__":
    main()
