"""mcTriton fused-add RMSNorm candidate for MetaX C500.

Contract (matches the deployed FusedAddRMSNormKernel* in the shipped
flashinfer norm.cuh, verified against an fp32 torch oracle):

    s        = float(x) + float(residual)            # fp32 add
    residual = bf16(s)                               # in-place, rounded
    x        = bf16(s * rsqrt(mean(s^2) + eps) * w)  # in-place, fp32 s
                                                     # (pre-rounding variance)

Two things are optimized, mattering in different regimes:

1. Kernel: one program per row, FP32 accumulation, mask elided when the hidden
   size is exactly the block width. This kernel moves ~2x the bytes of plain
   RMSNorm (read x, read residual, write residual, write x), so large-M rows
   are memory-bound and the win there comes from vectorized access, not
   dispatch.

2. Dispatch: the compiled kernel handle is cached and launched directly,
   bypassing Triton's per-call Python binder. Re-verified on this container
   (tests/probe_deployed.py): torch.cuda.current_stream() costs ~4 us while
   torch._C._cuda_getCurrentRawStream costs ~0.1 us for the same handle, and
   kernel[grid](...) costs ~14 us/call vs ~6 us for the cached
   CompiledKernel.run. Decode (M=1) is 5328 of 7272 captured production calls,
   so dispatch is the dominant regime.

Safety of the private ABI: the direct launch is only attempted when the
installed mcTriton is the tested major.minor and the CompiledKernel exposes the
run/function/packed_metadata attributes. Otherwise the normal `kernel[grid]`
launch is used. The cache key covers everything Triton specializes on that can
vary on this contract: M, hidden size, device index, and the 16-byte alignment
class of the pointers. Contiguity and the fixed bf16 dtypes are enforced by
supported(), so the row strides are exactly N. A key miss goes through the
normal JIT path under `torch.cuda.device(device)`, which compiles (or reuses)
the right specialization and initializes the device module handles there; the
cached path passes that device's raw stream on every call, so a stream switch
is honored and no stale stream handle is ever reused.

The current stream is read on every call: a cached stream would silently
launch on the wrong stream if the caller switched.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# Hidden sizes beyond this are not part of the captured contract and would
# produce an impractically wide single-program block; fall back instead.
_MAX_HIDDEN = 16384
# row * stride_x is int32 inside the kernel; keep the product in range.
_MAX_NUMEL = (1 << 31) - 1


@triton.jit
def _fused_add_rmsnorm_kernel(
    X, R, W,
    stride_x, stride_r,
    N, eps,
    BLOCK: tl.constexpr,
    EVEN: tl.constexpr,
):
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
    # residual <- bf16(x + residual), in place
    if EVEN:
        tl.store(R + row * stride_r + cols, s.to(R.dtype.element_ty))
    else:
        tl.store(R + row * stride_r + cols, s.to(R.dtype.element_ty), mask=cols < N)
    # variance over the fp32 sum BEFORE the bf16 rounding of residual
    var = tl.sum(s * s, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    if EVEN:
        wv = tl.load(W + cols).to(tl.float32)
    else:
        wv = tl.load(W + cols, mask=cols < N, other=0.0).to(tl.float32)
    y = s * rstd * wv
    # x <- bf16(norm(s) * weight), in place
    if EVEN:
        tl.store(X + row * stride_x + cols, y.to(X.dtype.element_ty))
    else:
        tl.store(X + row * stride_x + cols, y.to(X.dtype.element_ty), mask=cols < N)


# num_warps tuned on C500 for hidden 4096 with the 3-tensor fused-add traffic
# (tests/tune_warps.py + tests/tune_midm.py, median of 3 reps; tables in
# docs/run_log.md). Unlike plain RMSNorm (where 8 won), the fused-add kernel
# has a real mid-M occupancy effect: num_warps=2 is ~13% faster at M=721/809
# (reproduced in both sweeps), while 2/4/8 are within noise elsewhere and 16
# is clearly worse. Rule: 2 inside the measured band, 4 outside.
def _num_warps_for(M: int) -> int:
    return 2 if 384 <= M < 1024 else 4


def _raw_run_supported() -> bool:
    """The cached direct launch is a private mcTriton ABI. Pin the exact
    tested release (3.6.0, ignoring the MetaX build suffix) and require the
    attributes we bind; any other build uses the normal kernel[grid] path."""
    if not hasattr(torch._C, "_cuda_getCurrentRawStream"):
        return False
    return triton.__version__.split("+", 1)[0] == "3.6.0"


_RAW_RUN_OK = _raw_run_supported()
_launchers: dict[tuple, dict] = {}
_last_metadata: dict = {}
# Only bind the private stream helper when the tested build provides it; an
# unconditional binding would raise at import and make the kernel[grid]
# fallback unreachable (the whole point of _RAW_RUN_OK).
_raw_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None)


def _cache_key(x: torch.Tensor, residual: torch.Tensor,
               weight: torch.Tensor) -> tuple:
    """Everything Triton specializes on that can vary on this contract.

    Contiguity is enforced by the guard, so row strides are exactly N. Triton
    specializes 16-byte divisibility PER POINTER, so the key carries each
    pointer's low 4 bits (packed 4 bits apart; an OR of the three could
    collide two divisibility sets and reuse a binary compiled for a misaligned
    pointer). eps is normalized to a Python float before every launch, so the
    compiled scalar argument is always fp32 and int/float inputs share one
    specialization (it is therefore not part of the key). num_warps and
    BLOCK/EVEN are pure functions of M and N and are therefore covered."""
    M, N = x.shape
    align = ((x.data_ptr() & 15) << 8) | ((residual.data_ptr() & 15) << 4) | (weight.data_ptr() & 15)
    return (M, N, x.device.index, align)


def _select_use_raw(kernel) -> bool:
    """The cached direct launch needs the tested Triton release and the exact
    CompiledKernel attributes we bind; otherwise use kernel[grid]."""
    return bool(
        _RAW_RUN_OK
        and hasattr(kernel, "run")
        and hasattr(kernel, "function")
        and hasattr(kernel, "packed_metadata")
    )


def fused_add_rmsnorm_candidate_lean(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    cache_key: tuple | None = None,
) -> None:
    """Contract-assuming launch: residual <- bf16(x+residual);
    x <- bf16(rmsnorm(x+residual)*w). Callers must have checked supported().
    `cache_key` lets the guarded entry reuse the launcher key it already built."""
    M, N = x.shape
    device = x.device.index
    eps = float(eps)  # one fp32 scalar specialization for int and float eps
    key = cache_key if cache_key is not None else _cache_key(x, residual, weight)

    entry = _launchers.get(key)
    if entry is None:
        block = triton.next_power_of_2(N)
        even = block == N
        num_warps = _num_warps_for(M)
        # First compile must happen in the tensor's device context, or the
        # binary can be built for the wrong card. This call also launches the
        # kernel on the real arguments, so the mutation happens exactly once.
        # The launcher (not the CompiledKernel it returns) is what repeat
        # kernel[grid] calls must invoke; capture it for the fallback closure.
        launcher = _fused_add_rmsnorm_kernel[(M,)]
        with torch.cuda.device(device):
            kernel = launcher(
                x, residual, weight, N, N, N, eps,
                BLOCK=block, EVEN=even, num_warps=num_warps,
            )
            # Force device module-handle initialization here, under the right
            # device, so a later cached run cannot lazily load on another card.
            init_handles = getattr(kernel, "_init_handles", None)
            if callable(init_handles):
                init_handles()
        use_raw = _select_use_raw(kernel)
        entry = {
            "kernel": kernel,
            "use_raw": use_raw,
            "run": getattr(kernel, "run", None),
            "function": getattr(kernel, "function", None),
            "packed_metadata": getattr(kernel, "packed_metadata", None),
            "block": block,
            "even": even,
            "num_warps": num_warps,
        }
        # Prebuild the steady-state launch as one closure capturing the entry
        # fields, so a cached call is a dict lookup plus one call -- no
        # per-call dict reads or use_raw branch. M/N/device are fixed by the
        # cache key; the stream is still read live on every call.
        if use_raw:
            run = entry["run"]
            function = entry["function"]
            packed = entry["packed_metadata"]

            def _launch(x_, r_, w_, eps_, _run=run, _fn=function,
                        _packed=packed, _stream=_raw_stream, _dev=device,
                        _M=M, _N=N, _b=block, _e=even):
                _run(_M, 1, 1, _stream(_dev), _fn, _packed,
                     None, None, None,
                     x_, r_, w_, _N, _N, _N, float(eps_), _b, _e)
        else:
            def _launch(x_, r_, w_, eps_, _launcher=launcher,
                        _N=N, _b=block, _e=even, _nw=num_warps):
                _launcher(x_, r_, w_, _N, _N, _N, float(eps_),
                          BLOCK=_b, EVEN=_e, num_warps=_nw)
        entry["launch"] = _launch
        _launchers[key] = entry
        _last_metadata.clear()
        _last_metadata.update({
            "captured_m": M,
            "hidden": N,
            "device": device,
            "num_warps": num_warps,
            "block": block,
            "even": even,
            "launch_path": "cached-run" if use_raw else "kernel-grid",
            "n_regs": getattr(kernel, "n_regs", None),
            "n_spills": getattr(kernel, "n_spills", None),
            "triton_version": triton.__version__,
        })
        return

    # torch.cuda.current_stream() costs ~4 us on this MACA build -- more than
    # the entire kernel launch. The raw-stream helper returns the same handle
    # for ~0.1 us and is what Inductor uses for the same reason; the launch
    # closure reads it live on every call, so a stream switch is honored.
    entry["launch"](x, residual, weight, eps)


def candidate_metadata() -> dict:
    """Most recent compiled-specialization metadata, for benchmark provenance."""
    return dict(_last_metadata)


def _byte_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    """True when two tensors share storage and their byte spans overlap."""
    if a.data_ptr() == b.data_ptr():
        return True
    if a.untyped_storage().data_ptr() != b.untyped_storage().data_ptr():
        return False
    a0 = a.data_ptr()
    a1 = a0 + a.numel() * a.element_size()
    b0 = b.data_ptr()
    b1 = b0 + b.numel() * b.element_size()
    return a0 < b1 and b0 < a1


def supported(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor,
              eps: float) -> bool:
    """Dispatch guard: this kernel is only valid for the captured contract.

    Requires 2D bf16 CUDA tensors on the same device, contiguous x/residual,
    a unit-stride 1-D weight of the same hidden size, an int32-safe element
    count, a bounded hidden size, and a Python scalar eps. Exact x/residual
    aliasing (x is residual) is allowed because the deployed kernel and this
    kernel provably agree on it (both load the row before either store;
    verified in bench/correctness.py). Partial overlap is a race in BOTH
    implementations and is rejected here.
    """
    if not (isinstance(x, torch.Tensor) and isinstance(residual, torch.Tensor)
            and isinstance(weight, torch.Tensor)):
        return False
    if x.dtype != torch.bfloat16 or residual.dtype != torch.bfloat16 \
            or weight.dtype != torch.bfloat16:
        return False
    if x.device.type != "cuda" or residual.device != x.device or weight.device != x.device:
        return False
    if x.dim() != 2 or weight.dim() != 1 or residual.dim() != 2:
        return False
    if x.shape != residual.shape:
        return False
    M, N = x.shape
    if M <= 0 or N <= 0 or N > _MAX_HIDDEN:
        return False
    if x.numel() > _MAX_NUMEL:
        return False
    if not x.is_contiguous() or not residual.is_contiguous():
        return False
    if weight.stride(0) != 1 or weight.numel() != N:
        return False
    if not isinstance(eps, (int, float)) or isinstance(eps, bool):
        return False
    # Exact x is residual aliasing is the captured-and-verified case. Any
    # other shared storage with overlapping byte ranges is undefined in both
    # implementations. weight is loaded AFTER the residual store, so overlap
    # between weight and either mutated buffer would silently read updated
    # bytes; reject it too.
    if x.data_ptr() != residual.data_ptr() and _byte_overlap(x, residual):
        return False
    if _byte_overlap(weight, x) or _byte_overlap(weight, residual):
        return False
    return True


_DISPATCH: dict[tuple, object] = {}


def _fast_route_key(x: torch.Tensor, residual: torch.Tensor,
                    weight: torch.Tensor, eps: float) -> tuple | None:
    """Cheap contract-class key for the guarded entry.

    Only bf16 inputs with three provably disjoint buffers enter the hot
    dispatch cache; exact x/residual aliasing and any pointer-close pair
    bypass the cache and run the full `supported()` every call (those cases
    never occur in the captured production deployment). The key captures every
    property that can vary within a disjoint bf16 class — shape/device of both
    mutated buffers, contiguity, weight geometry, eps scalar kind — plus the
    per-pointer 16-byte alignment classes the compiled launcher specializes
    on."""
    if not (x.dtype is torch.bfloat16 and residual.dtype is torch.bfloat16
            and weight.dtype is torch.bfloat16):
        return None
    xs = x.shape
    M, N = xs
    # The class includes residual's logical shape and both other tensors'
    # devices: a same-numel residual of a different shape, or a tensor on
    # another device, must never share a cached acceptance with the captured
    # contract (the kernel indexes residual as [M, N]).
    if residual.shape != xs:
        return None
    dev = x.device.index
    if residual.get_device() != dev or weight.get_device() != dev:
        return None
    dx, dr, dw = x.data_ptr(), residual.data_ptr(), weight.data_ptr()
    wn = weight.numel()
    span = (M * N) << 1          # bf16 bytes for x/residual
    sw = wn << 1
    wide = span if span > sw else sw
    d = dx - dr
    if d < 0:
        d = -d
    if dx == dr or d < span:
        return None              # exact alias or possible partial overlap
    d = dw - dx
    if d < 0:
        d = -d
    if d < wide:
        return None              # weight may overlap a mutated buffer
    d = dw - dr
    if d < 0:
        d = -d
    if d < wide:
        return None
    # Only exact builtin int/float eps are accepted here; both are normalized
    # to float before launch, so the compiled scalar is always fp32. bool,
    # tensors, numpy scalars and subclasses bypass to the full guard.
    te = type(eps)
    if te is not float and te is not int:
        return None
    return (
        M, N, dev,
        ((dx & 15) << 8) | ((dr & 15) << 4) | (dw & 15),  # packed per-pointer alignment
        x.is_contiguous(), residual.is_contiguous(),
        wn, weight.dim(), weight.stride(0),
    )


def _baseline_fallback(x, residual, weight, eps) -> None:
    try:
        from baseline.deployed_fused_add_rmsnorm import fused_add_rmsnorm_baseline
    except ImportError:
        import pathlib
        import sys

        sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
        from baseline.deployed_fused_add_rmsnorm import fused_add_rmsnorm_baseline
    fused_add_rmsnorm_baseline(x, residual, weight, eps)


def fused_add_rmsnorm_candidate(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> None:
    """Guarded public entry (the one named in config.toml).

    Contract shapes use the lean mcTriton launch; everything else is routed to
    the deployed baseline, so an integrator importing this symbol can never get
    a silent wrong launch for an out-of-contract input. The full guard runs on
    the first call of each contract class (shape/dtype/layout/pointer-distance
    class); repeat calls pay only a cheap key build and a dict lookup."""
    try:
        key = _fast_route_key(x, residual, weight, eps)
    except Exception:
        key = None
    if key is None:
        # Unusual input (non-tensor, 0-d weight, alias, close pointers, ...).
        # Let the full guard decide; it rejects anything that is not the
        # captured contract, and accepted inputs use the uncached launch.
        if supported(x, residual, weight, eps):
            fused_add_rmsnorm_candidate_lean(x, residual, weight, eps)
        else:
            _baseline_fallback(x, residual, weight, eps)
        return
    target = _DISPATCH.get(key)
    if target is None:
        if not supported(x, residual, weight, eps):
            _DISPATCH[key] = False
            _baseline_fallback(x, residual, weight, eps)
            return
        # First call for this contract class: get or build the compiled
        # launcher. The key is (M, N, device, alignment, ...), so its first
        # four fields are exactly the launcher key.
        lean_key = key[:4]
        entry = _launchers.get(lean_key)
        if entry is None:
            # Compiles and launches once on this call.
            fused_add_rmsnorm_candidate_lean(x, residual, weight, eps,
                                             cache_key=lean_key)
            entry = _launchers[lean_key]
        else:
            entry["launch"](x, residual, weight, eps)
        if len(_DISPATCH) >= 1024:
            _DISPATCH.clear()
        _DISPATCH[key] = entry["launch"]
    elif target is False:
        _baseline_fallback(x, residual, weight, eps)
    else:
        # Steady state: one dict lookup and one call. The closure captures the
        # compiled specialization and reads the current raw stream live.
        target(x, residual, weight, eps)
