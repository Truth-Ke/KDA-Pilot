"""One-shot probe of the deployed plain-RMSNorm chain on MetaX C500.

Run inside the container on physical GPU 7:
    CUDA_VISIBLE_DEVICES=7 MACA_VISIBLE_DEVICES=7 REMOTE_GPU_ID=7 \
        /opt/conda/bin/python tests/probe_deployed.py

Verifies, against the installed packages and the live card (never assumptions):
  1. device identity: physical id / PCI bus / UUID from mx-smi;
  2. package versions actually imported (torch / triton / flashinfer);
  3. the deployed flashinfer AOT module and the .so path from /proc/self/maps;
  4. baseline semantics vs an independent fp32 torch oracle, and the
     no-input-mutation / dtype / stride contract;
  5. isolation: no sglang module is imported by the task-local baseline import;
  6. MACA dispatch facts used by the candidate: current_stream vs raw stream,
     kernel[grid] dispatch vs cached CompiledKernel.run.

This file is diagnostic evidence, not part of the acceptance path.
"""
from __future__ import annotations

import inspect
import re
import subprocess
import sys
import time

import torch

DEV = "cuda:0"


def banner(s):
    print(f"\n=== {s} ===", flush=True)


def smi_device(physical_id: int) -> dict:
    text = subprocess.check_output(["mx-smi"], text=True, timeout=30)
    out = {}
    lines = text.splitlines()
    row_re = re.compile(r"^\|\s*(\d+)\s+MetaX\s+(\S+)\s*\|")
    for i, line in enumerate(lines):
        m = row_re.match(line)
        if not m or int(m.group(1)) != physical_id:
            continue
        out["name"] = m.group(2)
        for follow in lines[i : i + 3]:
            b = re.search(r"\| (0000:[0-9a-fA-F:.]+)\s*\|", follow)
            if b:
                out["pci_bus_id"] = b.group(1)
        m2 = re.search(r"\| (\d+)\s+(\S+)\s*\|", lines[i])
        break
    for line in lines:
        m = re.search(r"GPU-([0-9a-fA-F-]{36})", line)
        if m:
            out.setdefault("uuids", []).append("GPU-" + m.group(1))
    return out


def oracle(x, w, eps):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w.float()).to(x.dtype)


def err(a, b):
    af, bf = a.float(), b.float()
    d = (af - bf).abs()
    return float(d.max()), float((d / bf.abs().clamp_min(1e-12)).max())


def loaded_so():
    hits = []
    with open("/proc/self/maps", encoding="utf-8") as handle:
        for line in handle:
            parts = line.split()
            if len(parts) < 6:
                continue
            path = parts[-1]
            if path.endswith(".so") and "flashinfer" in path and "aot" in path:
                hits.append(path)
    return sorted(set(hits))


def bench_call(fn, inner=2000, trials=5):
    """Return (event_us, wall_us) medians over trials, per call."""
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
    ev.sort()
    wl.sort()
    return ev[len(ev) // 2], wl[len(wl) // 2]


def main():
    torch.cuda.set_device(DEV)
    torch.set_grad_enabled(False)

    banner("device identity (mx-smi physical id from CUDA_VISIBLE_DEVICES)")
    import os

    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    physical = int(vis.split(",")[0]) if vis else -1
    print("CUDA_VISIBLE_DEVICES =", vis, "-> physical", physical)
    print("mx-smi:", smi_device(physical))
    print("torch device name:", torch.cuda.get_device_name(0))
    props = torch.cuda.get_device_properties(0)
    print("torch props: pci_bus_id=%s multi_processor_count=%s total_mem_GiB=%.1f"
          % (getattr(props, "pci_bus_id", "?"), getattr(props, "multi_processor_count", "?"),
             props.total_memory / 2**30))

    banner("versions")
    print("torch:", torch.__version__, "torch.version.cuda:", torch.version.cuda)
    import triton
    print("triton:", triton.__version__, triton.__file__)
    import flashinfer
    print("flashinfer:", getattr(flashinfer, "__version__", "?"), flashinfer.__file__)
    from flashinfer.norm import rmsnorm as fi_rmsnorm
    print("deployed symbol:", fi_rmsnorm, "module:", fi_rmsnorm.__module__)
    print("deployed source:", inspect.getsourcefile(fi_rmsnorm))

    banner("isolation")
    banned = [m for m in sys.modules if m == "sglang" or m.startswith("sglang.")]
    print("sglang modules loaded after baseline import:", banned[:5] or "NONE")

    banner("semantics vs independent fp32 oracle; contract checks")
    gen = torch.Generator(device=DEV).manual_seed(7)
    N = 4096
    for M in (1, 7, 46, 181, 1291, 8192):
        x = torch.randn(M, N, device=DEV, dtype=torch.bfloat16, generator=gen)
        w = torch.randn(N, device=DEV, dtype=torch.bfloat16, generator=gen)
        out = torch.empty_like(x)
        out.fill_(float("nan"))
        xc, wc = x.clone(), w.clone()
        ret = fi_rmsnorm(x, w, 1e-6, out, False)
        torch.cuda.synchronize()
        ref = oracle(x, w, 1e-6)
        ma, mr = err(out, ref)
        print(f"M={M:5d} ret_is_out={ret is out} max_abs={ma:.3e} max_rel={mr:.3e} "
              f"nan={bool(torch.isnan(out).any())} shape={tuple(out.shape)} "
              f"stride={out.stride()} dtype={out.dtype} "
              f"x_unmutated={torch.equal(x, xc)} w_unmutated={torch.equal(w, wc)}")

    banner("loaded flashinfer AOT .so")
    for p in loaded_so():
        print(p)

    banner("MACA dispatch facts")
    x1 = torch.randn(1, N, device=DEV, dtype=torch.bfloat16)
    w = torch.randn(N, device=DEV, dtype=torch.bfloat16)
    o1 = torch.empty_like(x1)
    raw = torch._C._cuda_getCurrentRawStream

    ev, wl = bench_call(lambda: torch.cuda.current_stream(), 20000, 5)
    print(f"torch.cuda.current_stream()      event={ev:7.3f}us wall={wl:7.3f}us")
    ev, wl = bench_call(lambda: raw(0), 20000, 5)
    print(f"_cuda_getCurrentRawStream(0)    event={ev:7.3f}us wall={wl:7.3f}us")
    ev, wl = bench_call(lambda: fi_rmsnorm(x1, w, 1e-6, o1, False), 2000, 5)
    print(f"deployed fi_rmsnorm (M=1)       event={ev:7.3f}us wall={wl:7.3f}us")

    # mcTriton dispatch cost: normal kernel[grid] vs cached CompiledKernel.run.
    import triton
    import triton.language as tl

    @triton.jit
    def _copy(X, Y, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        tl.store(Y + offs, tl.load(X + offs))

    xb = torch.randn(4096, device=DEV, dtype=torch.bfloat16)
    ob = torch.empty_like(xb)
    grid = (1,)
    kern = _copy[grid](xb, ob, BLOCK=4096, num_warps=8)
    torch.cuda.synchronize()
    print("kernel[grid] returned:", type(kern).__name__,
          "has run:", hasattr(kern, "run"), "has packed_metadata:", hasattr(kern, "packed_metadata"),
          "has function:", hasattr(kern, "function"))
    ev, wl = bench_call(lambda: _copy[grid](xb, ob, BLOCK=4096, num_warps=8), 2000, 5)
    print(f"copy kernel[grid] dispatch      event={ev:7.3f}us wall={wl:7.3f}us")
    run, fn_attr, meta = kern.run, kern.function, kern.packed_metadata
    ev, wl = bench_call(
        lambda: run(1, 1, 1, raw(0), fn_attr, meta, None, None, None, xb, ob, 4096), 2000, 5)
    print(f"copy cached run() dispatch      event={ev:7.3f}us wall={wl:7.3f}us")
    print("run signature:", inspect.signature(run))

    banner("done")


if __name__ == "__main__":
    main()
