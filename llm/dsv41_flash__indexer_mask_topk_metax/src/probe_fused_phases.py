"""Phase-level timing of the fused mask+topk pipeline pieces."""
import time

import torch

import src.candidate as C
from sglang.kernels.ops.attention.dsv4.topk import topk_transform_paged

dev = torch.device("cuda:0")
ROWS, LMAX, CAP, K = 60, 1_000_448, 2048, 512
g = torch.Generator(device="cpu").manual_seed(7)
blocks = torch.randint(0, LMAX // 8, (ROWS, CAP), generator=g).to(torch.int32).to(dev)
lens = torch.full((ROWS,), 131072, dtype=torch.int64, device=dev)
scores = torch.randn((ROWS, LMAX), device=dev)
page = C._identity_page_table(ROWS, LMAX, dev, 64)
out = torch.empty((ROWS, K), dtype=torch.int32, device=dev)
raw = torch.empty_like(out)
compact, tmp = C._fused_scratch(ROWS, CAP * 8, K, dev, torch.float32,
                                torch.int32)
page_c = C._identity_page_table(ROWS, CAP * 8, dev, 64)
nk = (blocks >= 0).sum(dim=1, dtype=torch.int32)


def bench(fn, iters=50):
    fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e3


def gather():
    C._gather_kept_tokens_kernel[(ROWS, CAP // 256)](
        compact, scores, blocks, nk, lens, scores.stride(0), blocks.stride(0),
        compact.stride(0), lens.stride(0), 256, 8, num_warps=8)


def topk(seq):
    topk_transform_paged(compact, seq, page_c, tmp, 64, None)


def remap():
    C._remap_topk_ids_kernel[(ROWS,)](
        out, raw, tmp, blocks, nk, lens, page,
        blocks.stride(0), page.stride(0), out.stride(0), lens.stride(0), 6, K,
        True, num_warps=4)


nks = torch.ones_like(nk)
blocks_one = torch.full_like(blocks, -1)
blocks_one[:, 0] = 0
lens_one = torch.ones_like(lens)
seq_full = nk * 8
seq_tiny = nks * 8
seq_512 = torch.full_like(nk, 512)

print("gather          ", round(bench(gather), 4), "ms")
print("topk seq_full   ", round(bench(lambda: topk(seq_full)), 4), "ms")
print("topk seq_512    ", round(bench(lambda: topk(seq_512)), 4), "ms")
print("topk seq_tiny   ", round(bench(lambda: topk(seq_tiny)), 4), "ms")
print("remap           ", round(bench(remap), 4), "ms")


def full():
    C.fused_mask_topk(scores, blocks, lens, page, out, 8, 64, raw)


def full_floor():
    C.fused_mask_topk(scores, blocks_one, lens_one, page, out, 8, 64, None)


print("fused full      ", round(bench(full), 4), "ms")
print("fused floor     ", round(bench(full_floor), 4), "ms")
print("torch sum       ", round(bench(lambda: (blocks >= 0).sum(dim=1, dtype=torch.int32)), 4), "ms")
