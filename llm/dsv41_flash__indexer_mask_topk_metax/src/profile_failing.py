"""Torch-profiler trace of the below-floor long-lens kernels (rows 60, lens 131072)."""
import json
import torch

from sglang.kernels.ops.attention.dsv4.candidate_blocks import (
    mask_candidate_scores_, select_candidate_block_mask)
import src.candidate as C
import src.mask_cuda as MC

dev = torch.device("cuda:0")
ROWS, LMAX, LENS = 60, 1_000_448, 131072
lens = torch.full((ROWS,), LENS, dtype=torch.int64, device=dev)
scores = torch.randn((ROWS, LMAX), device=dev)
cols = torch.arange(LMAX, device=dev)
scores.masked_fill_(cols[None, :] >= lens[:, None], -float("inf"))
ids, keep = select_candidate_block_mask(scores, lens, 2048, 8)
keep = keep.contiguous()
page = C._identity_page_table(ROWS, LMAX, dev, 64)
out = torch.empty((ROWS, 512), dtype=torch.int32, device=dev)
scratch = [torch.empty_like(scores) for _ in range(3)]


def run():
    mask_candidate_scores_(scratch[0], keep, lens, 8)
    C.mask_scores_shift(scratch[1], keep, lens, 8, 256, 8, 8)
    MC.mask_scores_cuda(scratch[2], keep, lens, 8, 8, 2048, "half")
    C.fused_mask_topk(scores, ids, lens, page, out, 8, 64)


with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                        torch.profiler.ProfilerActivity.CUDA]) as prof:
    for _ in range(5):
        run()
    torch.cuda.synchronize()

prof.export_chrome_trace("runs/run_dev_stopwindow/profile_failing_131072.json")
rows = []
for ev in prof.key_averages():
    if ev.device_time_total > 0:
        rows.append({"name": ev.key, "count": ev.count,
                     "cuda_total_us": ev.device_time_total,
                     "cuda_avg_us": ev.device_time_total / max(ev.count, 1)})
rows.sort(key=lambda r: -r["cuda_total_us"])
json.dump({"shape": {"rows": ROWS, "lens": LENS}, "kernels": rows},
          open("runs/run_dev_stopwindow/profile_failing_summary.json", "w"),
          indent=2)
for r in rows[:14]:
    print(f"{r['name'][:70]:70s} n={r['count']:3d} avg={r['cuda_avg_us']:9.1f} us")
