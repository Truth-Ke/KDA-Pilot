"""Final per-call cost decomposition at M=1 and M=8 (GPU 7 only, diagnostic).

Same bench_call method as bench/benchmark.py. Separates, in one process:
  adapter.call_baseline / adapter.call_candidate (harness path),
  solution.rmsnorm_candidate (library path),
  the bare cached CompiledKernel.run (launch floor).
"""
from __future__ import annotations

import statistics
import sys
import time
from pathlib import Path

import torch

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))
sys.path.insert(0, str(TASK_ROOT / "bench"))

import adapter  # noqa: E402
import solution.rmsnorm_mctriton as sol  # noqa: E402

DEV = "cuda:0"
N = 4096
RAW = torch._C._cuda_getCurrentRawStream


def bench_call(fn, inner, trials=7):
    torch.cuda.synchronize()
    ev, wl = [], []
    for _ in range(trials):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        w0 = time.perf_counter()
        s.record()
        for _ in range(inner):
            fn()
        e.record()
        e.synchronize()
        w1 = time.perf_counter()
        ev.append(s.elapsed_time(e) * 1000.0 / inner)
        wl.append((w1 - w0) * 1e6 / inner)
    return statistics.median(ev), statistics.median(wl)


def main():
    torch.cuda.set_device(DEV)
    torch.set_grad_enabled(False)
    gen = torch.Generator(device=DEV).manual_seed(77)
    w = torch.randn(N, device=DEV, dtype=torch.bfloat16, generator=gen)

    for M in (1, 8):
        x = torch.randn(M, N, device=DEV, dtype=torch.bfloat16, generator=gen)
        wl_case = {"tensors": {"arg.0": {"shape": [M, N], "dtype": "torch.bfloat16"},
                               "arg.1": {"shape": [N], "dtype": "torch.bfloat16"}},
                   "args": [None, None, 1e-6],
                   "result": {"shape": [M, N], "dtype": "torch.bfloat16"}}
        case = adapter.make_case(wl_case, device=torch.device(DEV), seed=5)
        inputs, outputs = case["inputs"], case["candidate_outputs"]
        out = outputs[0]

        # Build the solution's cached entry, then grab the bare launcher.
        sol.rmsnorm_candidate(x, w, 1e-6, out)
        entry = next(iter(sol._launchers.values()))
        run, function, meta, grid, dev_idx, specialized, n, block, even = entry
        assert specialized
        bare = lambda: run(grid, 1, 1, RAW(dev_idx), function, meta,
                           None, None, None, x, w, out, 1e-6, block)

        cand = lambda: sol.rmsnorm_candidate(x, w, 1e-6, out)
        h_adapter = lambda: adapter.call_candidate(wl_case, inputs, outputs)
        base = lambda: adapter.call_baseline(wl_case, inputs, outputs)

        print(f"\n=== M={M} (event/wall us per call) ===")
        for name, fn in (("bare cached run()", bare),
                         ("rmsnorm_candidate", cand),
                         ("adapter.call_candidate", h_adapter),
                         ("adapter.call_baseline", base)):
            ev, wl = bench_call(fn, 20000 if M <= 8 else 5000)
            print(f"  {name:24s} event={ev:7.3f} wall={wl:7.3f}")


if __name__ == "__main__":
    main()
