#!/usr/bin/env python3
"""Gate 1 Step-0 probe: legal candidate route on xcore1004 (C550, GPU7).

Checks, in order:
  1. platform facts (torch / triton / device / PCI via torch is not trusted);
  2. mcTriton int8 tl.dot, B loaded [K,N] (no transpose);
  3. mcTriton int8 tl.dot with tl.trans(B) from a [N,K] load (LDS_TRANS test);
  4. the score-kernel shape M=32 heads x N=64 x K=128 (heads as M).

Each case is compared against a torch int32 reference; exactness is the pass
criterion. Compile/launch errors are captured, not raised, so one failed route
does not hide the others. No service action; single GPU only.
"""
from __future__ import annotations

import json
import sys
import traceback

import torch
import triton
import triton.language as tl

M, N, K = 64, 64, 128


@triton.jit
def _dot_kn(A, B, C, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    """A [M,K] int8, B [K,N] int8 -> C [M,N] int32 (B loaded K-major)."""
    m = tl.arange(0, M)
    k = tl.arange(0, K)
    n = tl.arange(0, N)
    a = tl.load(A + m[:, None] * K + k[None, :])
    b = tl.load(B + k[:, None] * N + n[None, :])
    c = tl.dot(a, b, out_dtype=tl.int32)
    tl.store(C + m[:, None] * N + n[None, :], c)


@triton.jit
def _dot_nk_trans(A, B, C, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    """A [M,K] int8, B [N,K] int8 -> C = A @ B.T, C [M,N] int32."""
    m = tl.arange(0, M)
    n = tl.arange(0, N)
    k = tl.arange(0, K)
    a = tl.load(A + m[:, None] * K + k[None, :])
    b = tl.load(B + n[:, None] * K + k[None, :])
    c = tl.dot(a, tl.trans(b), out_dtype=tl.int32)
    tl.store(C + m[:, None] * N + n[None, :], c)


def _ref_kn(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    # MACA torch has no int matmul; CPU int64 is exact for int8 x int8 sums.
    return a.cpu().to(torch.int64) @ b.cpu().to(torch.int64)


def _ref_nk(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return a.cpu().to(torch.int64) @ b.cpu().to(torch.int64).T


def _run_case(name: str, kernel, a: torch.Tensor, b: torch.Tensor,
              ref: torch.Tensor, grid):
    out = torch.full((a.shape[0], ref.shape[1]), -17, dtype=torch.int32,
                     device=a.device)
    rec = {"case": name, "ok": False}
    try:
        kernel[grid](a, b, out, a.shape[0], ref.shape[1], a.shape[1],
                     num_warps=4)
        torch.cuda.synchronize()
        out_cpu = out.cpu().to(torch.int64)
        ref_cpu = ref.cpu().to(torch.int64)
        exact = int((out_cpu == ref_cpu).sum().item())
        total = ref_cpu.numel()
        rec.update({
            "exact": exact, "total": total,
            "max_abs": int((out_cpu - ref_cpu).abs().max().item()),
            "out_dtype": str(out.dtype),
        })
        rec["ok"] = exact == total
    except Exception as exc:  # compile/lower/launch failure is a result
        rec["error"] = f"{type(exc).__name__}: {exc}"[:800]
        rec["traceback_tail"] = traceback.format_exc().splitlines()[-4:]
    return rec


def _asm_check(kernel, a, b, c, grid):
    """Try to surface the lowering: int8 MMA present, LDS_TRANS absent."""
    rec = {"available": False}
    try:
        compiled = kernel.warmup(a, b, c, a.shape[0], c.shape[1], a.shape[1],
                                 grid=grid)
        rec["available"] = True
        rec["asm_keys"] = sorted(compiled.asm.keys())
        for key in ("ttgir", "llir", "ptx"):
            if key not in compiled.asm:
                continue
            text = compiled.asm[key]
            low = text.lower()
            rec[key] = {
                "has_i8_mma": ("16x16x16i8" in low or "mma" in low and "i8" in low),
                "has_lds_trans": "lds_trans" in low,
                "has_mxc_mma": "mxc_mma" in low or "mxc.mma" in low,
            }
    except Exception as exc:
        rec["error"] = f"{type(exc).__name__}: {exc}"[:400]
    return rec


def main() -> int:
    result = {
        "torch": torch.__version__,
        "triton": triton.__version__,
        "device_count": torch.cuda.device_count(),
        "device_name": torch.cuda.get_device_name(0),
        "device_capability": torch.cuda.get_device_capability(0),
        "device_props": {
            "multi_processor_count": torch.cuda.get_device_properties(0).multi_processor_count,
            "total_memory": torch.cuda.get_device_properties(0).total_memory,
        },
        "cases": [],
    }
    torch.manual_seed(0)
    dev = torch.device("cuda", 0)
    a = torch.randint(-128, 128, (M, K), dtype=torch.int8, device=dev)
    b_kn = torch.randint(-128, 128, (K, N), dtype=torch.int8, device=dev)
    b_nk = b_kn.t().contiguous()
    result["cases"].append(
        _run_case("int8_kn_M64_N64_K128", _dot_kn, a, b_kn,
                  _ref_kn(a, b_kn), (1,)))
    result["cases"].append(
        _run_case("int8_nk_trans_M64_N64_K128", _dot_nk_trans, a, b_nk,
                  _ref_nk(a, b_nk), (1,)))
    # Score-kernel geometry: M = 32 heads, N = 64 candidate columns, K = 128.
    a32 = torch.randint(-128, 128, (32, K), dtype=torch.int8, device=dev)
    result["cases"].append(
        _run_case("int8_heads32_N64_K128", _dot_kn, a32, b_kn,
                  _ref_kn(a32, b_kn), (1,)))
    # Masked / padded M=32 with N=64 (same tl.dot tile as NV's [H, BN]).
    result["asm"] = _asm_check(_dot_kn, a, b_kn,
                               torch.empty((M, N), dtype=torch.int32, device=dev),
                               (1,))
    print(json.dumps(result, indent=1))
    ok = all(c["ok"] for c in result["cases"])
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
