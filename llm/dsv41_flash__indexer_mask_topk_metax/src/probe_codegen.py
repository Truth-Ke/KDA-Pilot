"""Compile the mask/store variants into a private Triton cache so the
generated TTGIR/LLIR store lowering can be inspected offline."""
import torch
import src.candidate as C

dev = torch.device("cuda:0")
rows, width = 4, 4096
lens = torch.full((rows,), width, dtype=torch.int64, device=dev)
out = torch.empty((rows, width), dtype=torch.float32, device=dev)
keep = torch.zeros((rows, width // 8), dtype=torch.uint8, device=dev)
keep[:, ::2] = 1

C._probe_store_kernel[(rows * ((width + 4095) // 4096),)](
    out, lens, out.stride(0), lens.stride(0), 4096, 1, False, num_warps=8)
C._probe_store_kernel[(rows * ((width + 4095) // 4096),)](
    out, lens, out.stride(0), lens.stride(0), 4096, 1, True, num_warps=8)
C._probe_block_store_kernel[(rows * ((width + 4095) // 4096),)](
    out, keep, lens, out.stride(0), keep.stride(0), lens.stride(0), 8, 512, 1,
    2048, num_warps=8)
C.mask_scores_shift(out, keep, lens, 8, 256, 8, 4, 2048)
C.mask_scores_blocks_aligned(out, keep, lens, 8, 256, 8, 4, 2048)
torch.cuda.synchronize()
print("compiled")
