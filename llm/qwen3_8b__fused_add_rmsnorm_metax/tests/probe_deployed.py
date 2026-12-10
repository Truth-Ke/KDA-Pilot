"""One-shot probe of the deployed fused_add_rmsnorm chain on MetaX C500.

Run inside the container on physical GPU 6:
    CUDA_VISIBLE_DEVICES=6 MACA_VISIBLE_DEVICES=6 /opt/conda/bin/python tests/probe_deployed.py

Verifies (against the installed packages, not assumptions):
  1. symbol chain sgl_kernel -> flashinfer -> AOT module, loaded .so from /proc/self/maps
  2. in-place semantics on BOTH buffers vs an fp32 torch oracle
  3. aliasing / strided behavior of the deployed baseline
  4. isolation: importing sgl_kernel must not load sglang
  5. MACA dispatch facts: current_stream vs raw stream, kernel[grid] vs cached run
"""
from __future__ import annotations

import sys
import time

import torch

DEV = "cuda:0"


def banner(s):
    print(f"\n=== {s} ===", flush=True)


def oracle(x, r, w, eps):
    xf, rf = x.float(), r.float()
    s = xf + rf
    res_new = s.to(x.dtype)
    x_new = (s * torch.rsqrt(s.pow(2).mean(-1, keepdim=True) + eps) * w.float()).to(x.dtype)
    return x_new, res_new


def main():
    torch.cuda.set_device(DEV)
    torch.set_grad_enabled(False)
    banner("versions")
    print("torch:", torch.__version__)
    print("device:", torch.cuda.get_device_name(0))
    import triton
    print("triton:", triton.__version__, triton.__file__)
    import sgl_kernel
    print("sgl_kernel:", getattr(sgl_kernel, "__version__", "?"), sgl_kernel.__file__)
    import flashinfer
    print("flashinfer:", getattr(flashinfer, "__version__", "?"))
    banned = [m for m in sys.modules if m == "sglang" or m.startswith("sglang.")]
    print("sglang modules loaded after sgl_kernel import:", banned[:5] or "NONE")

    from sgl_kernel import fused_add_rmsnorm as deployed
    import inspect
    print("deployed symbol:", deployed, "module:", deployed.__module__)
    print("source:", inspect.getsourcefile(deployed))

    banner("semantics vs fp32 oracle (both mutated buffers)")
    gen = torch.Generator(device=DEV).manual_seed(7)
    for M in (1, 8, 181, 8192):
        N = 4096
        x = torch.randn(M, N, device=DEV, dtype=torch.bfloat16, generator=gen)
        r = torch.randn(M, N, device=DEV, dtype=torch.bfloat16, generator=gen)
        w = torch.randn(N, device=DEV, dtype=torch.bfloat16, generator=gen)
        x0, r0, w0 = x.clone(), r.clone(), w.clone()
        eps = 1e-6
        ret = deployed(x, r, w, eps)
        torch.cuda.synchronize()
        ox, orr = oracle(x0, r0, w0, eps)
        ex = (x.float() - ox.float()).abs().max().item()
        er = (r.float() - orr.float()).abs().max().item()
        print(f"M={M:5d} ret={ret} max_abs_err x={ex:.3e} residual={er:.3e} "
              f"w_unmutated={torch.equal(w, w0)} x_changed={not torch.equal(x, x0)} "
              f"r_changed={not torch.equal(r, r0)}")
        # residual must equal bf16(x0+r0) exactly (single fp32 add + round)
        print(f"        residual_bitexact_bf16(x0+r0)={torch.equal(r, (x0.float()+r0.float()).to(torch.bfloat16))}")

    banner("aliasing probe: x is residual (same tensor)")
    x = torch.randn(4, 4096, device=DEV, dtype=torch.bfloat16, generator=gen)
    x0 = x.clone()
    w = torch.randn(4096, device=DEV, dtype=torch.bfloat16, generator=gen)
    try:
        deployed(x, x, w, 1e-6)
        torch.cuda.synchronize()
        s = x0.float() * 2.0
        ox = (s * torch.rsqrt(s.pow(2).mean(-1, keepdim=True) + 1e-6) * w.float()).to(torch.bfloat16)
        print("aliased call ok; final buffer == norm(2x)*w:",
              bool(((x.float() - ox.float()).abs() <= 7e-2 + 2e-2 * ox.float().abs()).all()))
        print("aliased max_abs vs norm(2x)*w:", (x.float() - ox.float()).abs().max().item())
    except Exception as e:
        print("aliased call raised:", type(e).__name__, e)

    banner("strided probe (non-contiguous rows)")
    big = torch.randn(8, 8192, device=DEV, dtype=torch.bfloat16, generator=gen)
    xs = big[:, :4096]
    rs = big[:, 4096:]
    print("x contiguous:", xs.is_contiguous(), "stride:", xs.stride())
    try:
        deployed(xs, rs, w, 1e-6)
        torch.cuda.synchronize()
        print("strided call ok")
    except Exception as e:
        print("strided call raised:", type(e).__name__, str(e)[:200])

    banner("loaded .so (from /proc/self/maps, after the calls above)")
    import flashinfer.norm as fn
    mod = fn._norm_module
    print("flashinfer.norm._norm_module:", mod, getattr(mod, "__file__", None))
    seen = set()
    with open("/proc/self/maps") as h:
        for line in h:
            p = line.split()[-1]
            if p.endswith(".so") and ("flashinfer" in p or "sgl_kernel" in p or "mcoplib" in p):
                if p not in seen:
                    seen.add(p)
                    print("  ", p)

    banner("MACA dispatch facts")
    x = torch.randn(1, 4096, device=DEV, dtype=torch.bfloat16, generator=gen)
    r = torch.randn(1, 4096, device=DEV, dtype=torch.bfloat16, generator=gen)

    def bench_wall(f, n, label):
        for _ in range(50):
            f()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n):
            f()
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        us = (t1 - t0) * 1e6 / n
        print(f"{label:44s} {us:8.3f} us/call (wall, n={n})")
        return us

    bench_wall(lambda: torch.cuda.current_stream(), 2000, "torch.cuda.current_stream()")
    raw = torch._C._cuda_getCurrentRawStream
    bench_wall(lambda: raw(0), 2000, "torch._C._cuda_getCurrentRawStream(0)")
    print("same stream value:", torch.cuda.current_stream().cuda_stream == raw(0))
    bench_wall(lambda: deployed(x, r, w, 1e-6), 2000, "deployed sgl_kernel.fused_add_rmsnorm M=1")

    banner("mcTriton fused-add kernel: naive dispatch vs cached run")
    import triton.language as tl

    @triton.jit
    def _k(X, R, W, stride_x, stride_r, N, eps, BLOCK: tl.constexpr, EVEN: tl.constexpr):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        if EVEN:
            xv = tl.load(X + row * stride_x + cols).to(tl.float32)
            rv = tl.load(R + row * stride_r + cols).to(tl.float32)
        else:
            m = cols < N
            xv = tl.load(X + row * stride_x + cols, mask=m, other=0.0).to(tl.float32)
            rv = tl.load(R + row * stride_r + cols, mask=m, other=0.0).to(tl.float32)
        s = xv + rv
        if EVEN:
            tl.store(R + row * stride_r + cols, s.to(R.dtype.element_ty))
        else:
            tl.store(R + row * stride_r + cols, s.to(R.dtype.element_ty), mask=cols < N)
        var = tl.sum(s * s, axis=0) / N
        rstd = 1.0 / tl.sqrt(var + eps)
        if EVEN:
            wv = tl.load(W + cols).to(tl.float32)
        else:
            wv = tl.load(W + cols, mask=cols < N, other=0.0).to(tl.float32)
        y = s * rstd * wv
        if EVEN:
            tl.store(X + row * stride_x + cols, y.to(X.dtype.element_ty))
        else:
            tl.store(X + row * stride_x + cols, y.to(X.dtype.element_ty), mask=cols < N)

    M, N = 1, 4096
    xx = torch.randn(M, N, device=DEV, dtype=torch.bfloat16, generator=gen)
    rr = torch.randn(M, N, device=DEV, dtype=torch.bfloat16, generator=gen)
    xx0, rr0 = xx.clone(), rr.clone()
    t0 = time.perf_counter()
    with torch.cuda.device(0):
        compiled = _k[(M,)](xx, rr, w, N, N, N, 1e-6, BLOCK=4096, EVEN=True, num_warps=8)
    torch.cuda.synchronize()
    print(f"first compile+launch: {time.perf_counter()-t0:.2f} s; returned {type(compiled).__name__}")
    ox, orr = oracle(xx0, rr0, w, 1e-6)
    print("kernel err x:", (xx.float() - ox.float()).abs().max().item(),
          "residual:", (rr.float() - orr.float()).abs().max().item())
    print("has run/function/packed_metadata:", hasattr(compiled, "run"),
          hasattr(compiled, "function"), hasattr(compiled, "packed_metadata"))

    bench_wall(lambda: _k[(M,)](xx, rr, w, N, N, N, 1e-6, BLOCK=4096, EVEN=True, num_warps=8),
               500, "naive kernel[grid](...) M=1")
    run, function, meta = compiled.run, compiled.function, compiled.packed_metadata
    bench_wall(lambda: run(M, 1, 1, raw(0), function, meta, None, None, None,
                           xx, rr, w, N, N, N, 1e-6, 4096, True),
               2000, "cached CompiledKernel.run M=1")

    # event-time kernel cost at decode and prefill scales
    for M2 in (1, 8, 8192):
        xx2 = torch.randn(M2, N, device=DEV, dtype=torch.bfloat16, generator=gen)
        rr2 = torch.randn(M2, N, device=DEV, dtype=torch.bfloat16, generator=gen)
        with torch.cuda.device(0):
            c2 = _k[(M2,)](xx2, rr2, w, N, N, N, 1e-6, BLOCK=4096, EVEN=True, num_warps=8)
        torch.cuda.synchronize()
        inner = 200 if M2 < 1000 else 20
        st, en = torch.cuda.Event(True), torch.cuda.Event(True)
        torch.cuda.synchronize()
        st.record()
        for _ in range(inner):
            c2.run(M2, 1, 1, raw(0), c2.function, c2.packed_metadata, None, None, None,
                   xx2, rr2, w, N, N, N, 1e-6, 4096, True)
        en.record()
        en.synchronize()
        print(f"event kernel-only M={M2:5d}: {st.elapsed_time(en)*1000/inner:8.3f} us/call")
    print("\nPROBE DONE", flush=True)


if __name__ == "__main__":
    main()
