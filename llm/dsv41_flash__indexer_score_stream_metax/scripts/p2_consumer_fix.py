"""Consumer-convention check for global-column int8 logits.

Takes the default-route logits of a 2-request case (global columns), then runs
the deployed topk_transform_ragged_v2 twice:
  (a) row_starts omitted  -> ranks logits[i, 0:len]        (request-relative read)
  (b) row_starts = starts -> ranks logits[i, start:start+len]  (window read)
Reference (from the kernel's own logits): torch.topk(logits[i, start:start+len]).
Also prints the output tensor width/stride for seq_kv=123 (non-multiple-of-4)
to see the allocation padding.
"""
import json
import sys

sys.path.insert(0, "/root/metax_sglang/python")

import torch
import deep_gemm

from sglang.kernels.ops.attention.dsv4.topk import topk_transform_ragged_v2

dev = "cuda"
TOPK = 8


def main():
    torch.manual_seed(0)
    H, K = 32, 128
    n = 123  # non-multiple-of-4 packed KV
    starts = [0, 0, 60, 60]
    clens = [55, 50, 30, 40]
    rows = 4
    q = torch.randint(-4, 4, (rows, H, K), dtype=torch.int8, device=dev)
    kv = torch.randint(-8, 8, (n, K), dtype=torch.int8, device=dev)
    scales = torch.rand(n, device=dev) * 0.9 + 0.1
    weights = torch.rand(rows, H, device=dev) * 0.1
    ks = torch.tensor(starts,
                      dtype=torch.int32, device=dev)
    ln = torch.tensor(clens, dtype=torch.int32, device=dev)

    logits = deep_gemm.int8_mqa_logits(
        q, (kv, scales), weights, ks, ln + ks, clean_logits=False
    )
    shape = list(logits.shape)
    stride = list(logits.stride())

    ref = []
    for i in range(rows):
        s, L = starts[i], clens[i]
        window = logits[i, s : s + L]
        top = torch.topk(window, TOPK).indices + s
        ref.append(sorted(int(v) for v in top))

    def run(row_starts):
        out = torch.full((rows, TOPK), -1, dtype=torch.int32, device=dev)
        buf = torch.empty_strided(tuple(shape), tuple(stride), device=dev)
        buf.copy_(logits)
        topk_transform_ragged_v2(
            buf, ln, row_starts=row_starts, out_offsets=ks,
            out_indices=out,
        )
        torch.cuda.synchronize()
        return [sorted(int(v) for v in out[i] if v >= 0) for i in range(rows)]

    with_fix = run(ks)
    without = run(None)
    print(json.dumps({
        "shape": shape,
        "stride": stride,
        "ref_window_topk": ref,
        "with_row_starts": with_fix,
        "without_row_starts": without,
        "fix_matches_ref": [with_fix[i] == ref[i] for i in range(rows)],
        "no_fix_matches_ref": [without[i] == ref[i] for i in range(rows)],
    }, indent=1))


if __name__ == "__main__":
    main()
