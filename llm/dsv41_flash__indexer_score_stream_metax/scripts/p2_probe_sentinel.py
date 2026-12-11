"""Sentinel probe: exactly which (row, column) cells does int8_mqa_logits write?

Injection q=1,w=1,kv[c,0]=c+1 => a written cell (i,c) has value 32*(scored_col+1).
We pre-fill several same-size cached blocks with the sentinel -777, free them,
then make one call; any cell still -777 was not written by this call.
Two-request case: rows 0-3 start 0 (lens 10..13), rows 4-7 start 100 (lens 10..13).
"""
import json

import torch
import deep_gemm

dev = "cuda"


def main():
    # warmup on a different shape so module load / caches are not the call
    q0 = torch.ones((2, 32, 128), dtype=torch.int8, device=dev)
    kv0 = torch.ones((64, 128), dtype=torch.int8, device=dev)
    s0 = torch.ones(64, device=dev)
    w0 = torch.ones(2, 32, device=dev)
    ks0 = torch.zeros(2, dtype=torch.int32, device=dev)
    ke0 = torch.full((2,), 8, dtype=torch.int32, device=dev)
    deep_gemm.int8_mqa_logits(q0, (kv0, s0), w0, ks0, ke0, clean_logits=False)
    torch.cuda.synchronize()

    m, n = 8, 200
    starts = [0, 0, 0, 0, 100, 100, 100, 100]
    lens = [10, 11, 12, 13, 10, 11, 12, 13]
    q = torch.ones((m, 32, 128), dtype=torch.int8, device=dev)
    kv = torch.zeros((n, 128), dtype=torch.int8, device=dev)
    kv[:, 0] = torch.arange(1, n + 1, dtype=torch.int8, device=dev)
    scales = torch.ones(n, device=dev)
    weights = torch.ones(m, 32, device=dev)
    ks = torch.tensor(starts, dtype=torch.int32, device=dev)
    ln = torch.tensor(lens, dtype=torch.int32, device=dev)

    dummy = [torch.full((m, 768), -777.0, device=dev) for _ in range(4)]
    del dummy
    torch.cuda.synchronize()

    out = deep_gemm.int8_mqa_logits(
        q, (kv, scales), weights, ks, ln + ks, clean_logits=False
    )
    rec = (out.float() / 32.0 - 1.0).round().to(torch.int64)
    unwritten = out == -777.0

    rows = []
    for i in range(m):
        w = torch.nonzero(~unwritten[i]).flatten().tolist()
        # contiguous written ranges
        ranges = []
        for c in w:
            if ranges and c == ranges[-1][1] + 1:
                ranges[-1][1] = c
            else:
                ranges.append([c, c])
        ok = int((rec[i][~unwritten[i]] == torch.tensor(
            [c for c in w], device=dev, dtype=torch.int64)).sum())
        rows.append(
            {
                "start": starts[i],
                "len": lens[i],
                "written_ranges": ranges[:12],
                "n_written": len(w),
                "n_written_and_global_match": ok,
            }
        )
    print(json.dumps({"shape": list(out.shape), "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
