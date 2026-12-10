"""Focused repeat sweep: is the num_warps=2 win at mid-M real, and where does
it start/end? 3 reps per (M, warps), median reported. Task-local tuning only.
"""
from __future__ import annotations

import statistics
import torch
from tune_warps import _k, DEV, N, EPS


def main():
    torch.cuda.set_device(DEV)
    torch.set_grad_enabled(False)
    raw = torch._C._cuda_getCurrentRawStream
    gen = torch.Generator(device=DEV).manual_seed(13)
    w = torch.randn(N, device=DEV, dtype=torch.bfloat16, generator=gen)
    Ms = [181, 256, 384, 512, 721, 809, 1024, 1291, 2251, 8192]
    warps = [2, 4, 8]
    print(f"{'M':>6} " + " ".join(f"w={nw:<2d} med_us" for nw in warps) + "   best")
    for M in Ms:
        x = torch.randn(M, N, device=DEV, dtype=torch.bfloat16, generator=gen)
        r = torch.randn(M, N, device=DEV, dtype=torch.bfloat16, generator=gen)
        row = {}
        for nw in warps:
            with torch.cuda.device(0):
                c = _k[(M,)](x, r, w, N, N, N, EPS, BLOCK=4096, EVEN=True, num_warps=nw)
            torch.cuda.synchronize()
            inner = 100 if M <= 1291 else 30
            samples = []
            for rep in range(3):
                for _ in range(20):
                    c.run(M, 1, 1, raw(0), c.function, c.packed_metadata, None, None, None,
                          x, r, w, N, N, N, EPS, 4096, True)
                torch.cuda.synchronize()
                st, en = torch.cuda.Event(True), torch.cuda.Event(True)
                st.record()
                for _ in range(inner):
                    c.run(M, 1, 1, raw(0), c.function, c.packed_metadata, None, None, None,
                          x, r, w, N, N, N, EPS, 4096, True)
                en.record()
                en.synchronize()
                samples.append(st.elapsed_time(en) * 1000 / inner)
            row[nw] = statistics.median(samples)
        best = min(row, key=row.get)
        print(f"{M:>6} " + " ".join(f"{row[nw]:11.3f}" for nw in warps) + f"   w={best}")


if __name__ == "__main__":
    main()
