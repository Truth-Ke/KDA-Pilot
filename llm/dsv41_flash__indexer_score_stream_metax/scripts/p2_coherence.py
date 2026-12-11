"""Production-flow coherence test for the int8 prefill indexer (deployed tree).

Runs the deployed function pair exactly as `_publish_prefill_blocks` does:
  flat_index_logits_tiles(q, kv, weights, starts, lengths, context_lengths,
                          budget, width_align=4)
  topk_transform_ragged_v2(logits, compress_lens, out_offsets=request_starts,
                           out_indices=out)
and compares the selected flat-KV positions with a torch reference computed on
the *true* per-row windows [start_i, start_i + clen_i).

2 requests, 2 rows each, k=4.  If the production pair is coherent, the sets
match; if the kernel returns global-column logits while the consumer reads
request-relative columns, request 1's set differs (it ranks request 0's KV).
"""
import json
import sys

sys.path.insert(0, "/root/metax_sglang/python")

import torch

from sglang.kernels.ops.attention.dsv4.index_logits import flat_index_logits_tiles
from sglang.kernels.ops.attention.dsv4.topk import topk_transform_ragged_v2

dev = "cuda"


def main():
    torch.manual_seed(0)
    H, K, TOPK = 32, 128, 4
    lens_per_req = [68, 52]
    rows_per_req = [2, 2]
    starts = [0, lens_per_req[0]]
    clens = [60, 64, 44, 48]  # per row, <= its request's lens
    rows = sum(rows_per_req)
    columns = sum(lens_per_req)

    q = torch.randint(-4, 4, (rows, H, K), dtype=torch.int8, device=dev)
    kv = torch.randint(-8, 8, (columns, K), dtype=torch.int8, device=dev)
    scales = torch.rand(columns, device=dev) * 0.9 + 0.1
    weights = torch.rand(rows, H, device=dev) * 0.1

    ks = torch.tensor([starts[0], starts[0], starts[1], starts[1]],
                      dtype=torch.int32, device=dev)
    ln = torch.tensor(clens, dtype=torch.int32, device=dev)

    out_idx = torch.full((rows, TOPK), -1, dtype=torch.int32, device=dev)
    tiles = list(
        flat_index_logits_tiles(
            q=q,
            kv=(kv, scales),
            weights=weights,
            starts=ks,
            lengths=ln,
            context_lengths=lens_per_req,
            budget_bytes=512 << 20,
            width_align=4,
        )
    )
    info = []
    for tile, logits in tiles:
        info.append(
            {
                "tile": [tile.start, tile.stop],
                "shape": list(logits.shape),
                "stride": list(logits.stride()),
            }
        )
        topk_transform_ragged_v2(
            logits,
            ln[tile],
            out_offsets=ks[tile],
            out_indices=out_idx[tile],
        )
    torch.cuda.synchronize()

    # Reference scores on the true windows, float32, same formula.
    qf = q.float()
    kf = kv.float()
    ref_sets = []
    for i in range(rows):
        s, L = int(ks[i]), int(ln[i])
        dots = (qf[i].reshape(H, K) @ kf[s : s + L].t()).reshape(H, L)
        scores = (dots * weights[i][:, None]).sum(0) * scales[s : s + L]
        top = torch.topk(scores, TOPK).indices + s
        ref_sets.append(sorted(int(v) for v in top))

    prod_sets = [sorted(int(v) for v in out_idx[i] if v >= 0) for i in range(rows)]
    matches = [prod_sets[i] == ref_sets[i] for i in range(rows)]

    # What the selection looks like under the "global-column consumer" reading:
    # rank columns [0, clen) of the logits row (i.e. kv[0:clen]) and rebase by start.
    glob_sets = []
    logits0 = tiles[0][1]
    for i in range(rows):
        L = int(ln[i])
        s = int(ks[i])
        top = torch.topk(logits0[i, :L], TOPK).indices + s
        glob_sets.append(sorted(int(v) for v in top))

    print(
        json.dumps(
            {
                "tiles": info,
                "prod_sets": prod_sets,
                "ref_sets": ref_sets,
                "glob_consumer_sets": glob_sets,
                "match_ref": matches,
                "match_glob": [prod_sets[i] == glob_sets[i] for i in range(rows)],
                "out_idx": out_idx.tolist(),
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
