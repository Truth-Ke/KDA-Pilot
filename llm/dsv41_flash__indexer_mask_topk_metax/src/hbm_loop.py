"""Launch one kernel in a tight loop for mx-smi HBM/utilization sampling."""
import sys
import time

import torch

import src.candidate as C
import src.mask_cuda as MC
from sglang.kernels.ops.attention.dsv4.candidate_blocks import (
    mask_candidate_scores_, select_candidate_block_mask)

dev = torch.device("cuda:0")
ROWS, LMAX, LENS = 60, 1_000_448, 131072
kind, seconds = sys.argv[1], float(sys.argv[2])
lens = torch.full((ROWS,), LENS, dtype=torch.int64, device=dev)
scores = torch.randn((ROWS, LMAX), device=dev)
cols = torch.arange(LMAX, device=dev)
scores.masked_fill_(cols[None, :] >= lens[:, None], -float("inf"))
blocks, keep = select_candidate_block_mask(scores, lens, 2048, 8)
keep = keep.contiguous()
page = C._identity_page_table(ROWS, LMAX, dev, 64)
out = torch.empty((ROWS, 512), dtype=torch.int32, device=dev)
scratch = [torch.empty_like(scores) for _ in range(3)]

fns = {
    "deployed": lambda: mask_candidate_scores_(scratch[0], keep, lens, 8),
    "shift": lambda: C.mask_scores_shift(scratch[1], keep, lens, 8, 256, 8, 8),
    "half": lambda: MC.mask_scores_cuda(scratch[2], keep, lens, 8, 8, 2048, "half"),
    "fused": lambda: C.fused_mask_topk(scores, blocks, lens, page, out, 8, 64),
    "copy": lambda: scratch[0].copy_(scores),
}
fn = fns[kind]
for _ in range(3):
    fn()
torch.cuda.synchronize()
t0 = time.perf_counter()
n = 0
while time.perf_counter() - t0 < seconds:
    fn()
    n += 1
torch.cuda.synchronize()
dt = time.perf_counter() - t0
print(f"{kind}: {n} calls in {dt:.2f}s = {n/dt:.1f} calls/s")
