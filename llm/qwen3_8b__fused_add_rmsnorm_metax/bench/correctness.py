"""Two-layer correctness for MetaX fused-add RMSNorm (IN-PLACE contract).

Layer 1: Baseline vs independent FP32 oracle  -> the baseline's error envelope.
Layer 2: Candidate vs Baseline, and Candidate vs oracle -> added drift.

The layers are reported separately and never merged into one number, and BOTH
mutated buffers are verified separately: the normalized output (x) AND the
updated residual (llm_correctness_contract.md, Norm category). Run this BEFORE
tuning and freeze the contract from its output.

Oracle (cast order pinned from the shipped norm.cuh FusedAddRMSNormKernel* and
re-verified against the deployed binary by tests/probe_deployed.py):
    s        = float(x) + float(residual)          # fp32 add
    residual = bf16(s)                             # single add + round: the
                                                   # deployed residual is
                                                   # BIT-EXACT to this
    x        = bf16(s * rsqrt(mean(s^2) + eps) * weight)   # fp32 s, pre-round

Grid = every frozen captured row (bench/workloads.json) + edge rows required
by the Norm contract (rows 2 and 38 at hidden 4096, an alternate eps) +
aliasing, strided, guard, stream, public-entry-fallback, baseline-identity,
state-pool and adversarial dispatch probes.

The candidate side always calls the PUBLIC guarded entry
(solution.fused_add_rmsnorm_mctriton.fused_add_rmsnorm_candidate), so the
fallback path an integrator would use is exercised end to end. The recorded
`route` is metadata from supported().

Negative probes are recorded with expected_fail=True and must FAIL the
semantic checks for the report to pass: a no-residual-store kernel, a
rounded-residual-variance variant, and an allocating-new-buffers variant.

    python bench/correctness.py [--device cuda:0] [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

TASK_ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = Path(__file__).resolve().parent
for p in (str(TASK_ROOT), str(BENCH_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import baseline.deployed_fused_add_rmsnorm as baseline_mod  # noqa: E402
import solution.fused_add_rmsnorm_mctriton as solution_mod  # noqa: E402
import adapter as bench_adapter  # noqa: E402
import validate_workloads  # noqa: E402
from baseline.deployed_fused_add_rmsnorm import (  # noqa: E402
    assert_baseline_callable, assert_loaded_binary, assert_versions,
    fused_add_rmsnorm_baseline, loaded_binary_path,
)
import metax_gate  # noqa: E402
from solution.fused_add_rmsnorm_mctriton import (  # noqa: E402
    candidate_metadata, fused_add_rmsnorm_candidate,
    fused_add_rmsnorm_candidate_lean, supported,
)

ATOL = 7e-2
RTOL = 2e-2


def oracle(x, r, w, eps):
    s = x.float() + r.float()
    res_new = s.to(x.dtype)
    x_new = (s * torch.rsqrt(s.pow(2).mean(-1, keepdim=True) + eps) * w.float()).to(x.dtype)
    return x_new, res_new


def errors(a, b):
    af, bf = a.float(), b.float()
    diff = (af - bf).abs()
    denom = bf.abs().clamp_min(1e-12)
    return {
        "max_abs": float(diff.max()),
        "max_rel": float((diff / denom).max()),
        "rms": float(diff.pow(2).mean().sqrt()),
        "nan": bool(torch.isnan(af).any()),
        "inf": bool(torch.isinf(af).any()),
    }


def within(a, b, atol, rtol):
    af, bf = a.float(), b.float()
    return bool(((af - bf).abs() <= atol + rtol * bf.abs()).all())


def _finite(*tensors) -> bool:
    return all(bool(torch.isfinite(t).all()) for t in tensors)


def skip_self_test(device):
    """Prove the tolerance check rejects a skipped launch (raw input state)."""
    g = torch.Generator(device=device).manual_seed(0)
    x = torch.randn(2, 64, device=device, dtype=torch.bfloat16, generator=g)
    r = torch.randn(2, 64, device=device, dtype=torch.bfloat16, generator=g)
    w = torch.randn(64, device=device, dtype=torch.bfloat16, generator=g)
    ox, orr = oracle(x, r, w, 1e-6)
    if within(x, ox, ATOL, RTOL) and within(r, orr, ATOL, RTOL):
        raise SystemExit("skip self-test FAILED: unmutated state accepted as output")


def edge_rows():
    """Norm-category edge rows beyond the captured grid (contract: rows
    {1, 2, 38, large captured M}; 1 and 8192 are already captured).

    Hidden sizes beyond the captured 4096 exercise the kernel's masked branch
    (N=6144 -> block 8192, EVEN=False) and a second power-of-two block width
    (N=2048 -> block 2048, EVEN=True)."""
    def row(rid, M, N=4096, eps=1e-6):
        meta_x = {"dtype": "torch.bfloat16", "is_contiguous": True, "kind": "tensor",
                  "shape": [M, N], "storage_offset": 0, "stride": [N, 1]}
        meta_w = {"dtype": "torch.bfloat16", "is_contiguous": True, "kind": "tensor",
                  "shape": [N], "storage_offset": 0, "stride": [1]}
        return {"id": rid, "production": False, "scenario": "edge_contract",
                "function": "sglang.srt.layers.layernorm.fused_add_rmsnorm",
                "tensors": {"arg.0": meta_x, "arg.1": dict(meta_x), "arg.2": meta_w},
                "args": [meta_x, dict(meta_x), meta_w, eps], "kwargs": {}, "result": None,
                "observed_calls": 0, "warmup_calls": 0}
    return [
        row("edge__rows2__2x4096", 2),
        row("edge__rows38__38x4096", 38),
        row("edge__eps1e-5__38x4096", 38, eps=1e-5),
        row("edge__masked_n6144__4x6144", 4, N=6144),
        row("edge__pow2_n2048__4x2048", 4, N=2048),
    ]


def _record_dtype(meta: dict) -> torch.dtype:
    name = str(meta.get("dtype", "torch.bfloat16"))
    return getattr(torch, name.split(".", 1)[1])


def check_row(workload, device, seed):
    tensors = workload["tensors"]
    xm, rm, wm = tensors["arg.0"], tensors["arg.1"], tensors["arg.2"]
    eps = float(workload["args"][3])
    M, N = xm["shape"]
    x_dtype = _record_dtype(xm)
    r_dtype = _record_dtype(rm)
    w_dtype = _record_dtype(wm)
    gen = torch.Generator(device=device).manual_seed(seed)
    # Canonical contiguous values; the per-side buffers are materialized with
    # the RECORDED dtype/layout so a strided or fp16 workload row genuinely
    # exercises that route (the oracle sees the contiguous values).
    x0 = torch.randn(xm["shape"], device=device, dtype=x_dtype, generator=gen)
    r0 = torch.randn(rm["shape"], device=device, dtype=r_dtype, generator=gen)
    w = torch.randn(wm["shape"], device=device, dtype=w_dtype, generator=gen)
    w_before = w.clone()

    def _side(meta, values):
        stride = [int(v) for v in meta.get("stride", [N, 1])]
        if meta.get("is_contiguous", True):
            return values.clone()
        span = (M - 1) * stride[0] + (N - 1) * stride[1] + 1
        base = torch.empty(span, device=device, dtype=values.dtype)
        view = base.as_strided((M, N), stride)
        view.copy_(values)
        return view

    # Separate copies per side: in-place kernels must not share initial state.
    xb, rb = _side(xm, x0), _side(rm, r0)
    xc, rc = _side(xm, x0), _side(rm, r0)
    ptrs = {"xb": xb.data_ptr(), "rb": rb.data_ptr(), "xc": xc.data_ptr(),
            "rc": rc.data_ptr(), "w": w.data_ptr()}

    ret_b = fused_add_rmsnorm_baseline(xb, rb, w, eps)
    route = "mctriton" if supported(xc, rc, w, eps) else "baseline-fallback"
    ret_c = fused_add_rmsnorm_candidate(xc, rc, w, eps)
    torch.cuda.synchronize()

    ox, orr = oracle(x0, r0, w, eps)
    e_bo_x, e_bo_r = errors(xb, ox), errors(rb, orr)
    e_cb_x, e_cb_r = errors(xc, xb), errors(rc, rb)
    e_co_x, e_co_r = errors(xc, ox), errors(rc, orr)

    res_exact = (x0.float() + r0.float()).to(x0.dtype)
    checks = {
        "return_none_baseline": ret_b is None,
        "return_none_candidate": ret_c is None,
        "x_ptr_unchanged": xb.data_ptr() == ptrs["xb"] and xc.data_ptr() == ptrs["xc"],
        "residual_ptr_unchanged": rb.data_ptr() == ptrs["rb"] and rc.data_ptr() == ptrs["rc"],
        "weight_ptr_unchanged": w.data_ptr() == ptrs["w"],
        "x_vs_baseline_tol": within(xc, xb, ATOL, RTOL),
        "x_vs_oracle_tol": within(xc, ox, ATOL, RTOL),
        "residual_vs_baseline_tol": within(rc, rb, ATOL, RTOL),
        "residual_vs_oracle_tol": within(rc, orr, ATOL, RTOL),
        "residual_baseline_bitexact": bool(torch.equal(rb, res_exact)),
        "residual_candidate_bitexact": bool(torch.equal(rc, res_exact)),
        "x_shape": tuple(xc.shape) == tuple(xb.shape) == (M, N),
        "residual_shape": tuple(rc.shape) == tuple(rb.shape) == (M, N),
        "x_dtype": xc.dtype == xb.dtype == x_dtype,
        "residual_dtype": rc.dtype == rb.dtype == r_dtype,
        "device": xc.device == xb.device == rc.device == rb.device == device,
        "x_stride": xc.stride() == xb.stride(),
        "residual_stride": rc.stride() == rb.stride(),
        "contiguous": xc.is_contiguous() == xb.is_contiguous()
                      and rc.is_contiguous() == rb.is_contiguous(),
        "no_nan_inf": _finite(xb, rb, xc, rc),
        "x_mutated": not torch.equal(xc, x0),
        "residual_mutated": not torch.equal(rc, r0),
        # Both sides share this object and the check runs after both calls.
        "weight_unmutated": bool(torch.equal(w, w_before)),
    }
    if workload.get("fallback_probe"):
        checks["route_is_fallback"] = route == "baseline-fallback"
        checks["candidate_vs_baseline_exact"] = bool(
            torch.equal(xc, xb) and torch.equal(rc, rb))
    ok = all(checks.values())
    return {
        "id": workload["id"],
        "observed_calls": workload.get("observed_calls"),
        "production": workload.get("production", False),
        "fallback_probe": bool(workload.get("fallback_probe")),
        "x_dtype": str(x_dtype),
        "x_stride": list(xm.get("stride", [N, 1])),
        "route": route,
        "baseline_vs_oracle": {"x": e_bo_x, "residual": e_bo_r},
        "candidate_vs_baseline": {"x": e_cb_x, "residual": e_cb_r},
        "candidate_vs_oracle": {"x": e_co_x, "residual": e_co_r},
        "checks": checks,
        "ok": ok,
    }, ok


def _aliasing_one(device, seed, M):
    """x IS residual (exact alias). The deployed kernel loads the row before
    either store, so the final buffer must be norm(2x)*w; the candidate must
    agree. (Partial overlap is a race in both implementations and never occurs
    in the captured deployment; the guard rejects it rather than claiming it.)"""
    gen = torch.Generator(device=device).manual_seed(seed)
    x0 = torch.randn(M, 4096, device=device, dtype=torch.bfloat16, generator=gen)
    w = torch.randn(4096, device=device, dtype=torch.bfloat16, generator=gen)
    xb, xc = x0.clone(), x0.clone()
    ptr_b, ptr_c = xb.data_ptr(), xc.data_ptr()
    ret_b = fused_add_rmsnorm_baseline(xb, xb, w, 1e-6)
    route = "mctriton" if supported(xc, xc, w, 1e-6) else "baseline-fallback"
    ret_c = fused_add_rmsnorm_candidate(xc, xc, w, 1e-6)
    torch.cuda.synchronize()
    s = x0.float() * 2.0
    ox = (s * torch.rsqrt(s.pow(2).mean(-1, keepdim=True) + 1e-6) * w.float()).to(torch.bfloat16)
    checks = {
        "return_none_baseline": ret_b is None,
        "return_none_candidate": ret_c is None,
        "buffer_ptr_unchanged": xb.data_ptr() == ptr_b and xc.data_ptr() == ptr_c,
        "buffer_mutated": not torch.equal(xc, x0),
        "no_nan_inf": _finite(xb, xc),
        "candidate_vs_baseline_tol": within(xc, xb, ATOL, RTOL),
        "candidate_vs_oracle_tol": within(xc, ox, ATOL, RTOL),
    }
    ok = all(checks.values())
    return {
        "id": f"probe__alias_x_is_residual__{M}x4096", "route": route,
        "checks": checks,
        "candidate_vs_baseline": errors(xc, xb),
        "candidate_vs_oracle_norm2x": errors(xc, ox),
        "ok": ok,
    }, ok


def aliasing_probes(device, seed):
    """Exact aliasing at the call-count-dominant decode shape (M=1), a small
    shape, and a prefill shape."""
    rows, ok_all = [], True
    for M in (1, 4, 8192):
        row, ok = _aliasing_one(device, seed + M, M)
        rows.append(row)
        ok_all = ok_all and ok
    return rows, ok_all


def guard_probe(device, seed):
    """Negative tests for the dispatch guard: only the captured contract is
    accepted; everything else must route to the deployed baseline."""
    gen = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn(4, 4096, device=device, dtype=torch.bfloat16, generator=gen)
    r = torch.randn(4, 4096, device=device, dtype=torch.bfloat16, generator=gen)
    w = torch.randn(4096, device=device, dtype=torch.bfloat16, generator=gen)
    base = torch.randn(8 * 4096, device=device, dtype=torch.bfloat16, generator=gen)
    ox = base[: 4 * 4096].view(4, 4096)
    orr = base[2 * 4096 : 6 * 4096].view(4, 4096)
    cases = {
        "normal_contract": (supported(x, r, w, 1e-6), True),
        "exact_alias": (supported(x, x, w, 1e-6), True),
        "fp16_rejected": (supported(x.half(), r.half(), w.half(), 1e-6), False),
        "cpu_rejected": (supported(x.cpu(), r.cpu(), w.cpu(), 1e-6), False),
        "non_contiguous_rejected": (
            supported(torch.randn(8, 8192, device=device, dtype=torch.bfloat16,
                                  generator=gen)[:, :4096], r, w, 1e-6), False),
        "short_weight_rejected": (supported(x, r, w[:4095], 1e-6), False),
        "wrong_weight_ndim_rejected": (supported(x, r, w.view(1, 4096), 1e-6), False),
        "bad_eps_type_rejected": (supported(x, r, w, torch.tensor(1e-6)), False),
        "partial_overlap_rejected": (supported(ox, orr, w, 1e-6), False),
        "weight_overlap_rejected": (supported(ox, r, ox.view(-1)[:4096].view(4096), 1e-6), False),
        "empty_m_rejected": (
            supported(torch.empty(0, 4096, device=device, dtype=torch.bfloat16),
                      torch.empty(0, 4096, device=device, dtype=torch.bfloat16), w, 1e-6), False),
        "huge_hidden_rejected": (
            supported(torch.empty(1, 16385, device=device, dtype=torch.bfloat16),
                      torch.empty(1, 16385, device=device, dtype=torch.bfloat16),
                      torch.empty(16385, device=device, dtype=torch.bfloat16), 1e-6), False),
        "mixed_device_rejected": (supported(x, r.cpu(), w, 1e-6), False),
        "wrong_residual_shape_rejected": (
            supported(x, r.view(2, 8192), w, 1e-6), False),
        "short_residual_rejected": (supported(x, r[:2], w, 1e-6), False),
        "cpu_weight_rejected": (supported(x, r, w.cpu(), 1e-6), False),
    }
    # The fast route cache must partition exactly what supported() decides on:
    # a class-valid key must never be shared by a residual of another logical
    # shape or by a tensor on another device. Carve the three buffers from one
    # allocation at disjoint byte offsets so the key is a real class key (not
    # the conservative close-pointer bypass caused by adjacent small allocs).
    buf = torch.randn(36864, device=device, dtype=torch.bfloat16, generator=gen)
    xo = buf[:16384].view(4, 4096)
    ro = buf[16384:32768].view(4, 4096)
    wo = buf[32768:36864]
    key_ok = solution_mod._fast_route_key(xo, ro, wo, 1e-6)
    partition = {
        name: (k is None or k != key_ok) for name, k in {
            "wrong_residual_shape": solution_mod._fast_route_key(
                xo, ro.view(2, 8192), wo, 1e-6),
            "cpu_residual": solution_mod._fast_route_key(xo, ro.cpu(), wo, 1e-6),
            "cpu_weight": solution_mod._fast_route_key(xo, ro, wo.cpu(), 1e-6),
        }.items()
    }
    ok = (all(got == expected for got, expected in cases.values())
          and key_ok is not None and all(partition.values()))
    return {
        "id": "probe__guard_negative_cases__4x4096",
        "route": "guard-only",
        "cases": {name: {"got": got, "expected": expected}
                  for name, (got, expected) in cases.items()},
        "fast_key_partition": partition,
        "ok": ok,
    }, ok


def public_entry_fallback_probe(device, seed):
    """The PUBLIC entry must route unsupported inputs to the deployed baseline
    and match it exactly: a strided view and an fp16 tensor."""
    gen = torch.Generator(device=device).manual_seed(seed)
    w = torch.randn(4096, device=device, dtype=torch.bfloat16, generator=gen)

    big_b = torch.randn(8, 8192, device=device, dtype=torch.bfloat16, generator=gen)
    big_c = big_b.clone()
    xb, rb = big_b[:, :4096], big_b[:, 4096:]
    xc, rc = big_c[:, :4096], big_c[:, 4096:]
    ptrs = {"xb": xb.data_ptr(), "rb": rb.data_ptr(), "xc": xc.data_ptr(), "rc": rc.data_ptr()}
    ret_b = fused_add_rmsnorm_baseline(xb, rb, w, 1e-6)
    route_str = "mctriton" if supported(xc, rc, w, 1e-6) else "baseline-fallback"
    ret_c = fused_add_rmsnorm_candidate(xc, rc, w, 1e-6)
    torch.cuda.synchronize()
    strided_checks = {
        "route_is_fallback": route_str == "baseline-fallback",
        "return_none_baseline": ret_b is None,
        "return_none_candidate": ret_c is None,
        "pointers_unchanged": all(
            t.data_ptr() == ptrs[k] for k, t in
            (("xb", xb), ("rb", rb), ("xc", xc), ("rc", rc))),
        "matches_baseline_exactly": bool(torch.equal(xc, xb) and torch.equal(rc, rb)),
        "stride_preserved": xc.stride() == xb.stride() and rc.stride() == rb.stride(),
    }

    w16 = w.half()
    x16_b = torch.randn(4, 4096, device=device, dtype=torch.float16, generator=gen)
    r16_b = torch.randn(4, 4096, device=device, dtype=torch.float16, generator=gen)
    x16_c, r16_c = x16_b.clone(), r16_b.clone()
    ptrs16 = {"xb": x16_b.data_ptr(), "rb": r16_b.data_ptr(),
              "xc": x16_c.data_ptr(), "rc": r16_c.data_ptr()}
    ret_b16 = fused_add_rmsnorm_baseline(x16_b, r16_b, w16, 1e-6)
    route_fp16 = "mctriton" if supported(x16_c, r16_c, w16, 1e-6) else "baseline-fallback"
    ret_c16 = fused_add_rmsnorm_candidate(x16_c, r16_c, w16, 1e-6)
    torch.cuda.synchronize()
    fp16_checks = {
        "route_is_fallback": route_fp16 == "baseline-fallback",
        "return_none_baseline": ret_b16 is None,
        "return_none_candidate": ret_c16 is None,
        "pointers_unchanged": all(
            t.data_ptr() == ptrs16[k] for k, t in
            (("xb", x16_b), ("rb", r16_b), ("xc", x16_c), ("rc", r16_c))),
        "matches_baseline_exactly": bool(
            torch.equal(x16_c, x16_b) and torch.equal(r16_c, r16_b)),
    }
    # Route-cache collision: warm the fast path for the 4x4096 class, then pass
    # a same-numel residual of a different logical shape. A cached acceptance
    # that ignored residual.shape would silently launch and return None; the
    # correct fallback calls the deployed baseline, which rejects the pair.
    xw = torch.randn(4, 4096, device=device, dtype=torch.bfloat16, generator=gen)
    rw = torch.randn(4, 4096, device=device, dtype=torch.bfloat16, generator=gen)
    warm_ret = fused_add_rmsnorm_candidate(xw, rw, w, 1e-6)
    torch.cuda.synchronize()
    try:
        fused_add_rmsnorm_candidate(xw, rw.view(2, 8192), w, 1e-6)
        bad_shape_raised = False
    except Exception:
        bad_shape_raised = True
    collision_checks = {
        "warm_call_returns_none": warm_ret is None,
        "wrong_shape_falls_back_and_raises": bad_shape_raised,
    }

    ok = (all(strided_checks.values()) and all(fp16_checks.values())
          and all(collision_checks.values()))
    return {
        "id": "probe__public_entry_fallback__strided_and_fp16",
        "route": "baseline-fallback",
        "strided_checks": strided_checks,
        "fp16_checks": fp16_checks,
        "collision_checks": collision_checks,
        "ok": ok,
    }, ok


def baseline_identity_probe(device, seed):
    """Positive assertions plus negative drift tests for the pinned baseline."""
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn(2, 4096, device=device, dtype=torch.bfloat16, generator=g)
    r = torch.randn(2, 4096, device=device, dtype=torch.bfloat16, generator=g)
    w = torch.randn(4096, device=device, dtype=torch.bfloat16, generator=g)
    fused_add_rmsnorm_baseline(x, r, w, 1e-6)
    torch.cuda.synchronize()

    checks = {"assert_versions_passes": True, "assert_binary_passes": True,
              "wrong_sha_raises": False, "wrong_suffix_raises": False,
              "wrong_version_raises": False}
    try:
        assert_versions()
        assert_loaded_binary(force=True)
    except Exception as exc:  # noqa: BLE001
        checks["assert_versions_passes"] = False
        checks["assert_binary_passes"] = False
        checks["error"] = repr(exc)
    try:
        assert_loaded_binary(expected_sha256="0" * 64, force=True)
    except RuntimeError:
        checks["wrong_sha_raises"] = True
    try:
        baseline_mod.loaded_binary_path(expected_suffix="no/such/baseline.so")
    except RuntimeError:
        checks["wrong_suffix_raises"] = True
    try:
        assert_versions(expected={"sgl_kernel": "0.0.0"})
    except RuntimeError:
        checks["wrong_version_raises"] = True
    ok = all(checks.get(k, False) for k in (
        "assert_versions_passes", "assert_binary_passes", "wrong_sha_raises",
        "wrong_suffix_raises", "wrong_version_raises"))
    return {
        "id": "probe__baseline_identity_assertions",
        "route": "baseline-identity",
        "checks": checks,
        "binary": loaded_binary_path(),
        "ok": ok,
    }, ok


@triton.jit
def _mutates_weight_kernel(X, R, W, stride_x, stride_r, N, eps,
                           BLOCK: tl.constexpr, EVEN: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    if EVEN:
        xv = tl.load(X + row * stride_x + cols).to(tl.float32)
        rv = tl.load(R + row * stride_r + cols).to(tl.float32)
        wv = tl.load(W + cols).to(tl.float32)
    else:
        m = cols < N
        xv = tl.load(X + row * stride_x + cols, mask=m, other=0.0).to(tl.float32)
        rv = tl.load(R + row * stride_r + cols, mask=m, other=0.0).to(tl.float32)
        wv = tl.load(W + cols, mask=cols < N, other=0.0).to(tl.float32)
    s = xv + rv
    if EVEN:
        tl.store(R + row * stride_r + cols, s.to(R.dtype.element_ty))
    else:
        tl.store(R + row * stride_r + cols, s.to(R.dtype.element_ty), mask=cols < N)
    var = tl.sum(s * s, axis=0) / N
    y = s * (1.0 / tl.sqrt(var + eps)) * wv
    if EVEN:
        tl.store(X + row * stride_x + cols, y.to(X.dtype.element_ty))
        # mutate weight on purpose: the negative under test
        tl.store(W + cols, (wv * 2.0).to(W.dtype.element_ty))
    else:
        tl.store(X + row * stride_x + cols, y.to(X.dtype.element_ty), mask=cols < N)
        tl.store(W + cols, (wv * 2.0).to(W.dtype.element_ty), mask=cols < N)


def negative_mutates_weight_probe(device, seed):
    """A variant that writes into weight must fail the weight-unchanged check;
    recorded as an expected-fail row."""
    M, N = 4, 4096
    g = torch.Generator(device=device).manual_seed(seed)
    x0 = torch.randn(M, N, device=device, dtype=torch.bfloat16, generator=g)
    r0 = torch.randn(M, N, device=device, dtype=torch.bfloat16, generator=g)
    w0 = torch.randn(N, device=device, dtype=torch.bfloat16, generator=g)
    w = w0.clone()
    xc, rc = x0.clone(), r0.clone()
    block = triton.next_power_of_2(N)
    _mutates_weight_kernel[(M,)](xc, rc, w, N, N, N, 1e-6,
                                 BLOCK=block, EVEN=(block == N))
    torch.cuda.synchronize()
    checks = {
        "weight_unmutated": bool(torch.equal(w, w0)),
        "residual_mutated": not torch.equal(rc, r0),
        "x_mutated": not torch.equal(xc, x0),
    }
    ok = all(checks.values())
    return {
        "id": "probe__negative_mutates_weight",
        "route": "negative-variant",
        "expected_fail": True,
        "checks": checks,
        "ok": ok,
    }, ok


@triton.jit
def _no_residual_store_kernel(X, R, W, stride_x, stride_r, N, eps,
                              BLOCK: tl.constexpr, EVEN: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    if EVEN:
        xv = tl.load(X + row * stride_x + cols).to(tl.float32)
        rv = tl.load(R + row * stride_r + cols).to(tl.float32)
        wv = tl.load(W + cols).to(tl.float32)
    else:
        m = cols < N
        xv = tl.load(X + row * stride_x + cols, mask=m, other=0.0).to(tl.float32)
        rv = tl.load(R + row * stride_r + cols, mask=m, other=0.0).to(tl.float32)
        wv = tl.load(W + cols, mask=cols < N, other=0.0).to(tl.float32)
    s = xv + rv
    # residual store deliberately omitted
    var = tl.sum(s * s, axis=0) / N
    y = s * (1.0 / tl.sqrt(var + eps)) * wv
    if EVEN:
        tl.store(X + row * stride_x + cols, y.to(X.dtype.element_ty))
    else:
        tl.store(X + row * stride_x + cols, y.to(X.dtype.element_ty), mask=cols < N)


def negative_no_residual_store_probe(device, seed):
    """A kernel without the residual store must fail the residual semantic
    checks; recorded as an expected-fail row."""
    M, N = 4, 4096
    g = torch.Generator(device=device).manual_seed(seed)
    x0 = torch.randn(M, N, device=device, dtype=torch.bfloat16, generator=g)
    r0 = torch.randn(M, N, device=device, dtype=torch.bfloat16, generator=g)
    w = torch.randn(N, device=device, dtype=torch.bfloat16, generator=g)
    xb, rb = x0.clone(), r0.clone()
    xc, rc = x0.clone(), r0.clone()
    fused_add_rmsnorm_baseline(xb, rb, w, 1e-6)
    block = triton.next_power_of_2(N)
    _no_residual_store_kernel[(M,)](xc, rc, w, N, N, N, 1e-6,
                                    BLOCK=block, EVEN=(block == N))
    torch.cuda.synchronize()
    res_exact = (x0.float() + r0.float()).to(torch.bfloat16)
    checks = {
        "residual_bitexact": bool(torch.equal(rc, res_exact)),
        "residual_vs_baseline_tol": within(rc, rb, ATOL, RTOL),
        "residual_mutated": not torch.equal(rc, r0),
    }
    ok = all(checks.values())
    return {
        "id": "probe__negative_no_residual_store",
        "route": "negative-variant",
        "expected_fail": True,
        "checks": checks,
        "ok": ok,
    }, ok


def negative_rounded_residual_variance_probe(device, seed):
    """Computing the variance from the bf16-rounded residual is the wrong cast
    order. The frozen output tolerance is scale-invariant enough that it may
    not catch the final-x drift, so the semantic gate is the rstd/cast-order
    comparison; the measured x drift is reported too. Expected-fail row."""
    M, N = 38, 4096
    g = torch.Generator(device=device).manual_seed(seed)
    x0 = torch.randn(M, N, device=device, dtype=torch.bfloat16, generator=g)
    r0 = torch.randn(M, N, device=device, dtype=torch.bfloat16, generator=g)
    w = torch.randn(N, device=device, dtype=torch.bfloat16, generator=g)
    s_fp32 = x0.float() + r0.float()
    s_bf16 = s_fp32.to(torch.bfloat16)
    rstd_correct = torch.rsqrt(s_fp32.pow(2).mean(-1, keepdim=True) + 1e-6)
    rstd_wrong = torch.rsqrt(s_bf16.float().pow(2).mean(-1, keepdim=True) + 1e-6)
    y_correct = (s_fp32 * rstd_correct * w.float()).to(torch.bfloat16)
    y_wrong = (s_bf16.float() * rstd_wrong * w.float()).to(torch.bfloat16)
    max_abs = float((y_wrong.float() - y_correct.float()).abs().max())
    max_rstd_abs = float((rstd_wrong - rstd_correct).abs().max())
    checks = {
        "cast_order_rstd_match": bool(torch.equal(rstd_wrong, rstd_correct)),
        "output_within_tolerance": within(y_wrong, y_correct, ATOL, RTOL),
    }
    ok = all(checks.values())
    return {
        "id": "probe__negative_rounded_residual_variance",
        "route": "negative-variant",
        "expected_fail": True,
        "checks": checks,
        "max_abs_output_drift": max_abs,
        "max_abs_rstd_drift": max_rstd_abs,
        "note": "output_within_tolerance may be true; the frozen bf16 rtol is "
                "larger than the rounding-induced drift, so cast-order is "
                "gated semantically by the rstd comparison",
        "ok": ok,
    }, ok


def negative_allocates_new_buffers_probe(device, seed):
    """A Python variant that returns fresh tensors and leaves the inputs
    untouched must fail the in-place contract checks. Expected-fail row."""
    M, N = 4, 4096
    g = torch.Generator(device=device).manual_seed(seed)
    x0 = torch.randn(M, N, device=device, dtype=torch.bfloat16, generator=g)
    r0 = torch.randn(M, N, device=device, dtype=torch.bfloat16, generator=g)
    w = torch.randn(N, device=device, dtype=torch.bfloat16, generator=g)
    ptrs = (x0.data_ptr(), r0.data_ptr())
    x_before, r_before = x0.clone(), r0.clone()  # snapshots for the mutation checks
    x_out, r_out = oracle(x0, r0, w, 1e-6)  # fresh tensors, inputs untouched
    checks = {
        "x_ptr_unchanged": x0.data_ptr() == ptrs[0],
        "residual_ptr_unchanged": r0.data_ptr() == ptrs[1],
        "x_mutated": not torch.equal(x0, x_before),
        "residual_mutated": not torch.equal(r0, r_before),
        "fresh_outputs_are_not_inputs": x_out.data_ptr() != x0.data_ptr()
                                        and r_out.data_ptr() != r0.data_ptr(),
    }
    ok = all(checks.values())
    return {
        "id": "probe__negative_allocates_new_buffers",
        "route": "negative-variant",
        "expected_fail": True,
        "checks": checks,
        "ok": ok,
    }, ok


def state_pool_probe(device, seed):
    """Fresh-state invariants: identical slot state on both sides, overflow
    raises, and pool capacity covers the recorded calibrated inner count."""
    workloads = json.loads((BENCH_DIR / "workloads.json").read_text())
    production = [w for w in workloads if w.get("production")]
    results = {}
    results_path = BENCH_DIR / "results.jsonl"
    if results_path.exists():
        for line in results_path.read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("event") == "result" and rec.get("status") == "PASSED":
                results[rec["id"]] = rec
    details = {}
    ok = True
    for workload in production:
        case = bench_adapter.make_case(workload, device=device, seed=seed)
        inputs = case["inputs"]
        bp = inputs["pools"]["baseline"]
        cp = inputs["pools"]["candidate"]
        n = min(bp["cap"], cp["cap"], 8)
        bench_adapter.prepare_baseline(workload, inputs, n)
        bench_adapter.prepare_candidate(workload, inputs, n)
        identical = all(
            torch.equal(bp["vx"][i], cp["vx"][i])
            and torch.equal(bp["vr"][i], cp["vr"][i])
            for i in range(n)
        )
        overflow_b = overflow_c = False
        try:
            bench_adapter.prepare_baseline(workload, inputs, bp["cap"] + 1)
        except RuntimeError:
            overflow_b = True
        try:
            bench_adapter.prepare_candidate(workload, inputs, cp["cap"] + 1)
        except RuntimeError:
            overflow_c = True
        rec = results.get(workload["id"])
        inner = None
        if rec:
            inner = max(rec["baseline"]["inner_iterations"],
                        rec["candidate"]["inner_iterations"])
        capacity_ok = inner is None or bp["cap"] >= inner
        row_ok = identical and overflow_b and overflow_c and capacity_ok
        ok = ok and row_ok
        details[workload["id"]] = {"identical_slots": identical,
                                   "overflow_raises": overflow_b and overflow_c,
                                   "capacity": bp["cap"], "inner": inner,
                                   "capacity_ok": capacity_ok}
        del case
        torch.cuda.empty_cache()
    return {
        "id": "probe__adapter_state_pools",
        "route": "adapter-only",
        "rows": details,
        "ok": ok,
    }, ok


def alignment_cache_key_probe(device, seed):
    """Aligned vs misaligned contiguous inputs must produce different cache
    keys and both must be numerically correct."""
    M, N = 4, 4096
    g = torch.Generator(device=device).manual_seed(seed)
    base_a = torch.randn(M * N + 8, device=device, dtype=torch.bfloat16, generator=g)
    base_b = torch.randn(M * N + 8, device=device, dtype=torch.bfloat16, generator=g)
    x_a = base_a[: M * N].view(M, N)
    x_b = base_b[1 : 1 + M * N].view(M, N)
    r_a = torch.randn(M, N, device=device, dtype=torch.bfloat16, generator=g)
    r_b = torch.randn(M, N, device=device, dtype=torch.bfloat16, generator=g)
    w = torch.randn(N, device=device, dtype=torch.bfloat16, generator=g)
    key_a = solution_mod._cache_key(x_a, r_a, w)
    key_b = solution_mod._cache_key(x_b, r_b, w)
    key_no_align_a = (key_a[0], key_a[1], key_a[2])
    key_no_align_b = (key_b[0], key_b[1], key_b[2])

    x_a0, r_a0 = x_a.clone(), r_a.clone()
    x_b0, r_b0 = x_b.clone(), r_b.clone()
    solution_mod.fused_add_rmsnorm_candidate_lean(x_a, r_a, w, 1e-6)
    solution_mod.fused_add_rmsnorm_candidate_lean(x_b, r_b, w, 1e-6)

    # Triton specializes divisibility PER POINTER. Two combinations with the
    # same OR of the three low-bit masks must still be keyed separately: an OR
    # key would reuse a binary compiled with a divisibility hint that the
    # actual pointer cannot honor (vectorized access on a misaligned buffer).
    base_c = torch.randn(M * N + 1, device=device, dtype=torch.bfloat16, generator=g)
    base_d = torch.randn(M * N + 1, device=device, dtype=torch.bfloat16, generator=g)
    x_c = base_c[1 : 1 + M * N].view(M, N)   # misaligned x, aligned r/w
    r_c = torch.randn(M, N, device=device, dtype=torch.bfloat16, generator=g)
    w_c = torch.randn(N, device=device, dtype=torch.bfloat16, generator=g)
    x_d = torch.randn(M, N, device=device, dtype=torch.bfloat16, generator=g)
    r_d = base_d[1 : 1 + M * N].view(M, N)   # aligned x, misaligned r
    w_d = torch.randn(N, device=device, dtype=torch.bfloat16, generator=g)
    key_c = solution_mod._cache_key(x_c, r_c, w_c)
    key_d = solution_mod._cache_key(x_d, r_d, w_d)
    or_c = (x_c.data_ptr() | r_c.data_ptr() | w_c.data_ptr()) & 15
    or_d = (x_d.data_ptr() | r_d.data_ptr() | w_d.data_ptr()) & 15
    x_c0, r_c0 = x_c.clone(), r_c.clone()
    x_d0, r_d0 = x_d.clone(), r_d.clone()
    solution_mod.fused_add_rmsnorm_candidate_lean(x_c, r_c, w_c, 1e-6)
    solution_mod.fused_add_rmsnorm_candidate_lean(x_d, r_d, w_d, 1e-6)
    torch.cuda.synchronize()
    oxa, ora = oracle(x_a0, r_a0, w, 1e-6)
    oxb, orb = oracle(x_b0, r_b0, w, 1e-6)
    oxc, orc = oracle(x_c0, r_c0, w_c, 1e-6)
    oxd, ord_ = oracle(x_d0, r_d0, w_d, 1e-6)
    checks = {
        "keys_differ": key_a != key_b,
        "alignment_components_differ": key_a[3] != key_b[3],
        "unkeyed_tuple_equal": key_no_align_a == key_no_align_b,
        "aligned_correct": within(x_a, oxa, ATOL, RTOL) and within(r_a, ora, ATOL, RTOL),
        "misaligned_correct": within(x_b, oxb, ATOL, RTOL) and within(r_b, orb, ATOL, RTOL),
        "mixed_or_would_collide": or_c == or_d,
        "mixed_per_pointer_keys_differ": key_c[3] != key_d[3],
        "mixed_a_correct": within(x_c, oxc, ATOL, RTOL) and within(r_c, orc, ATOL, RTOL),
        "mixed_b_correct": within(x_d, oxd, ATOL, RTOL) and within(r_d, ord_, ATOL, RTOL),
    }
    ok = all(checks.values())
    return {
        "id": "probe__alignment_cache_key",
        "route": "dispatch-only",
        "checks": checks,
        "key_aligned": repr(key_a),
        "key_misaligned": repr(key_b),
        "ok": ok,
    }, ok


def eps_scalar_type_probe(device, seed):
    """eps is normalized to a Python float before every launch, so Triton's
    compiled scalar argument is always fp32: int and float eps inputs share
    one specialization and the launcher key is deliberately eps-independent
    (asserted by launcher_key_epsilon_independent). The guard that matters is
    per-call correctness: int 1, int 2, a small float and float 1.0 run
    sequentially on one contract class and each must match the fp32 oracle.
    int 2 running after int 1 on the cached launcher is the direct evidence
    that Triton's int32 / equal-to-1 specialization cannot be reached."""
    M, N = 4, 4096
    g = torch.Generator(device=device).manual_seed(seed)
    w = torch.randn(N, device=device, dtype=torch.bfloat16, generator=g)
    xp = torch.randn(4, M, N, device=device, dtype=torch.bfloat16, generator=g)
    rp = torch.randn(4, M, N, device=device, dtype=torch.bfloat16, generator=g)
    calls = {}
    for eps, slot in ((1, 0), (2, 1), (1e-6, 2), (1.0, 3)):
        x, r = xp[slot], rp[slot]
        x0, r0 = x.clone(), r.clone()
        ret = fused_add_rmsnorm_candidate(x, r, w, eps)
        torch.cuda.synchronize()
        ox, orr = oracle(x0, r0, w, eps)
        calls[f"eps_{eps!r}_correct"] = (
            ret is None and within(x, ox, ATOL, RTOL)
            and within(r, orr, ATOL, RTOL))
    checks = dict(calls)
    # eps is normalized to float before every launch, so the launcher key must
    # not depend on the eps object (one fp32 scalar specialization).
    launcher_keys = {solution_mod._cache_key(xp[s], rp[s], w) for s in range(4)}
    checks["launcher_key_epsilon_independent"] = len(launcher_keys) == 1
    ok = all(checks.values())
    return {
        "id": "probe__eps_scalar_specialization",
        "route": "dispatch-only",
        "checks": checks,
        "ok": ok,
    }, ok


def monkeypatch_rejected_probe(device, seed):
    """Monkey-patching the shared sgl_kernel baseline symbol must be rejected
    by the baseline identity gate; the probe reverts the patch in a finally."""
    import sgl_kernel

    checks = {}
    assert_baseline_callable()
    checks["clean_callable_ok"] = True
    original = sgl_kernel.fused_add_rmsnorm

    def _wrong(*_args, **_kwargs):
        raise AssertionError("patched baseline must never run")

    try:
        sgl_kernel.fused_add_rmsnorm = _wrong
        try:
            assert_baseline_callable()
            checks["monkeypatch_rejected"] = False
        except RuntimeError:
            checks["monkeypatch_rejected"] = True
    finally:
        sgl_kernel.fused_add_rmsnorm = original
    assert_baseline_callable()
    checks["reverted_ok"] = True
    ok = all(checks.values())
    return {
        "id": "probe__monkeypatch_rejected",
        "route": "identity-gate",
        "checks": checks,
        "ok": ok,
    }, ok


def version_arity_guard_probe(device, seed):
    """The private cached-run ABI must be rejected for the wrong Triton release
    or a kernel missing the bound attributes; the public entry must still be
    correct through kernel[grid]."""
    checks = {}
    original_version = triton.__version__
    original_ok = solution_mod._RAW_RUN_OK
    # This probe deliberately compiles a kernel-grid launcher; keep the
    # production dispatch metadata intact for the report's provenance.
    meta_before = dict(solution_mod._last_metadata)
    try:
        triton.__version__ = "3.5.0"
        checks["wrong_version_rejected"] = solution_mod._raw_run_supported() is False
        triton.__version__ = original_version
        checks["object_rejected"] = solution_mod._select_use_raw(object()) is False

        class _Stub:
            run = object()
            function = object()

        checks["missing_metadata_rejected"] = solution_mod._select_use_raw(_Stub()) is False

        M, N = 3, 4096
        g = torch.Generator(device=device).manual_seed(seed)
        x0 = torch.randn(M, N, device=device, dtype=torch.bfloat16, generator=g)
        r0 = torch.randn(M, N, device=device, dtype=torch.bfloat16, generator=g)
        w = torch.randn(N, device=device, dtype=torch.bfloat16, generator=g)
        key = solution_mod._cache_key(x0, r0, w)
        solution_mod._launchers.pop(key, None)
        solution_mod._RAW_RUN_OK = False
        xc, rc = x0.clone(), r0.clone()
        fused_add_rmsnorm_candidate(xc, rc, w, 1e-6)
        torch.cuda.synchronize()
        ox, orr = oracle(x0, r0, w, 1e-6)
        checks["kernel_grid_path_correct"] = (
            within(xc, ox, ATOL, RTOL) and within(rc, orr, ATOL, RTOL))
        checks["metadata_reports_kernel_grid"] = (
            candidate_metadata().get("launch_path") == "kernel-grid")
        # Second call on the same contract class and the SAME buffers (values
        # restored) so the dispatch key is identical and the cached non-raw
        # launch closure is what runs -- the path a non-3.6.0 build would use
        # for every repeat call. It must not raise and must stay correct.
        xc.copy_(x0)
        rc.copy_(r0)
        torch.cuda.synchronize()
        try:
            fused_add_rmsnorm_candidate(xc, rc, w, 1e-6)
            torch.cuda.synchronize()
            second_ran = True
        except Exception:
            second_ran = False
        checks["kernel_grid_second_call_ran"] = second_ran
        checks["kernel_grid_second_call_correct"] = bool(
            second_ran and within(xc, ox, ATOL, RTOL)
            and within(rc, orr, ATOL, RTOL))
        solution_mod._launchers.pop(key, None)
    finally:
        triton.__version__ = original_version
        solution_mod._RAW_RUN_OK = original_ok
        solution_mod._last_metadata.clear()
        solution_mod._last_metadata.update(meta_before)
    ok = all(checks.values())
    return {
        "id": "probe__version_arity_guard",
        "route": "dispatch-only",
        "checks": checks,
        "ok": ok,
    }, ok


def device_key_probe(device, seed):
    """The cache key embeds the device index. Multi-device execution is not
    exercised on this single-GPU task; this proves the key component."""
    M, N = 4, 4096
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn(M, N, device=device, dtype=torch.bfloat16, generator=g)
    r = torch.randn(M, N, device=device, dtype=torch.bfloat16, generator=g)
    w = torch.randn(N, device=device, dtype=torch.bfloat16, generator=g)
    key = solution_mod._cache_key(x, r, w)
    other_device_key = key[:2] + (key[2] + 1,) + key[3:]
    checks = {
        "device_component_present": key[2] == x.device.index,
        "different_device_key_differs": other_device_key != key,
    }
    ok = all(checks.values())
    return {
        "id": "probe__device_cache_key",
        "route": "dispatch-only",
        "checks": checks,
        "note": "single-GPU task: multi-device execution is not exercised",
        "ok": ok,
    }, ok


def weight_numel_guard_necessity_probe(device, seed):
    """Demonstrate that the weight-numel check is load-bearing.

    Bypassing `supported()` and launching with a short weight makes the kernel
    read past the tensor's logical end and apply the wrong weight. The short
    weight is a view of a buffer whose element at index N-1 is a 1000.0
    sentinel, so the bypass output's last column is scaled by the sentinel and
    differs from the full-weight oracle by far more than the frozen tolerance.
    (A standalone short allocation would read allocator padding and a real GPU
    fault cannot be captured safely in-process; the sentinel makes the failure
    deterministic and memory-safe for the test while still being an
    out-of-bounds read relative to the tensor.)"""
    M, N = 4, 4096
    g = torch.Generator(device=device).manual_seed(seed)
    x0 = torch.randn(M, N, device=device, dtype=torch.bfloat16, generator=g)
    r0 = torch.randn(M, N, device=device, dtype=torch.bfloat16, generator=g)
    w_ref = torch.randn(N, device=device, dtype=torch.bfloat16, generator=g)
    w_buf = torch.empty(N, device=device, dtype=torch.bfloat16)
    w_buf[: N - 1] = w_ref[: N - 1]
    w_buf[N - 1] = 1000.0
    w_short = w_buf[: N - 1]

    guard_rejected = not supported(x0, r0, w_short, 1e-6)
    ox, orr = oracle(x0, r0, w_ref, 1e-6)
    numeric_detected = False
    crash_detected = False
    try:
        xc, rc = x0.clone(), r0.clone()
        solution_mod.fused_add_rmsnorm_candidate_lean(xc, rc, w_short, 1e-6)
        torch.cuda.synchronize()
        numeric_detected = not (within(xc, ox, ATOL, RTOL)
                                and within(rc, orr, ATOL, RTOL))
    except Exception:  # noqa: BLE001
        crash_detected = True
    checks = {
        "guard_rejected": guard_rejected,
        "bypass_fails": bool(numeric_detected or crash_detected),
    }
    ok = all(checks.values())
    oob_within_allocation = bool(int(w_buf.numel()) >= N
                                 and int(w_short.numel()) == N - 1)
    return {
        "id": "probe__weight_numel_guard_necessity",
        "route": "dispatch-only",
        "checks": checks,
        "failure_kind": ("numeric_mismatch" if numeric_detected
                         else ("launch_error" if crash_detected else "none")),
        "oob_read_relative_to_tensor": oob_within_allocation,
        "sentinel_index": N - 1,
        "note": "the short weight's last element is a sentinel; the bypass "
                "launch reads it and produces a large deterministic mismatch",
        "ok": ok,
    }, ok


def stream_probe(device, seed):
    """The kernel must run on the caller's CURRENT stream.

    Detection power: before each side-stream call, a large matmul is queued on
    the DEFAULT stream and deliberately left running. The side stream is
    independent of it. If the kernel honors the caller's stream, it runs on the
    side stream and the side-stream copy sees mutated outputs; if it launched
    on the default stream instead, it sits behind the dummy matmul and the copy
    reads the unmodified inputs. A final default-stream call catches a stale
    handle leaking in the other direction."""
    gen = torch.Generator(device=device).manual_seed(seed)
    x0 = torch.randn(4, 4096, device=device, dtype=torch.bfloat16, generator=gen)
    r0 = torch.randn(4, 4096, device=device, dtype=torch.bfloat16, generator=gen)
    w = torch.randn(4096, device=device, dtype=torch.bfloat16, generator=gen)
    eps = 1e-6
    ox, orr = oracle(x0, r0, w, eps)
    torch.cuda.synchronize()

    route = "mctriton" if supported(x0, r0, w, eps) else "baseline-fallback"
    # Warm the specialization on the default stream so a first-call compile
    # cannot hide a stream-adherence bug.
    fused_add_rmsnorm_candidate(x0.clone(), r0.clone(), w, eps)
    torch.cuda.synchronize()

    init_x = x0[:1].to("cpu")
    init_r = r0[:1].to("cpu")
    streams = [torch.cuda.Stream(device=device) for _ in range(2)]
    correctness_checks: list[bool] = []
    side_stream_checks: list[bool] = []
    for stream in streams:
        xc, rc = x0.clone(), r0.clone()
        torch.cuda.synchronize()
        a = torch.randn(8192, 8192, device=device, dtype=torch.bfloat16, generator=gen)
        b = torch.randn(8192, 8192, device=device, dtype=torch.bfloat16, generator=gen)
        dummy = a @ b
        with torch.cuda.stream(stream):
            fused_add_rmsnorm_candidate(xc, rc, w, eps)
            cpu_x = xc[:1].to("cpu")
            cpu_r = rc[:1].to("cpu")
            done = torch.cuda.Event()
            done.record(stream)
        done.synchronize()
        side_stream_checks.append(bool(
            not torch.equal(cpu_x, init_x) or not torch.equal(cpu_r, init_r)))
        torch.cuda.synchronize()  # drain the dummy matmul
        correctness_checks.append(within(xc, ox, ATOL, RTOL) and within(rc, orr, ATOL, RTOL))
        del a, b, dummy

    xc, rc = x0.clone(), r0.clone()
    fused_add_rmsnorm_candidate(xc, rc, w, eps)
    torch.cuda.synchronize()
    correctness_checks.append(within(xc, ox, ATOL, RTOL) and within(rc, orr, ATOL, RTOL))
    ok = all(correctness_checks) and all(side_stream_checks)
    return {
        "id": "probe__stream_switch__4x4096",
        "route": route,
        "stream_correctness_checks": correctness_checks,
        "side_stream_launch_checks": side_stream_checks,
        "ok": ok,
    }, ok


def strided_probe(device, seed):
    """Non-contiguous rows (stride (8192,1) views). The PUBLIC entry must fall
    back and match the deployed baseline exactly."""
    gen = torch.Generator(device=device).manual_seed(seed)
    big_b = torch.randn(8, 8192, device=device, dtype=torch.bfloat16, generator=gen)
    big_c = big_b.clone()
    w = torch.randn(4096, device=device, dtype=torch.bfloat16, generator=gen)
    xb, rb = big_b[:, :4096], big_b[:, 4096:]
    xc, rc = big_c[:, :4096], big_c[:, 4096:]
    x0, r0 = xb.clone(), rb.clone()
    fused_add_rmsnorm_baseline(xb, rb, w, 1e-6)
    route = "mctriton" if supported(xc, rc, w, 1e-6) else "baseline-fallback"
    ret_c = fused_add_rmsnorm_candidate(xc, rc, w, 1e-6)
    torch.cuda.synchronize()
    ox, orr = oracle(x0, r0, w, 1e-6)
    checks = {
        "route_is_fallback": route == "baseline-fallback",
        "return_none": ret_c is None,
        "matches_baseline_exactly": bool(torch.equal(xc, xb) and torch.equal(rc, rb)),
        "candidate_vs_oracle_tol": within(xc, ox, ATOL, RTOL) and within(rc, orr, ATOL, RTOL),
        "stride_preserved": xc.stride() == xb.stride() and rc.stride() == rb.stride(),
    }
    ok = all(checks.values())
    return {
        "id": "probe__strided_rows__8x4096_stride8192", "route": route,
        "checks": checks,
        "candidate_vs_baseline": {"x": errors(xc, xb), "residual": errors(rc, rb)},
        "candidate_vs_oracle": {"x": errors(xc, ox), "residual": errors(rc, orr)},
        "ok": ok,
    }, ok


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--json", type=Path)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.set_grad_enabled(False)

    validate_workloads.validate_file(BENCH_DIR / "workloads.json")
    assert_versions()
    assert_baseline_callable()
    metax_gate.assert_no_banned_imports()
    skip_self_test(device)
    # Load the baseline AOT module, then pin its path and sha256.
    warm_x = torch.zeros(2, 4096, device=device, dtype=torch.bfloat16)
    warm_r = torch.zeros(2, 4096, device=device, dtype=torch.bfloat16)
    warm_w = torch.zeros(4096, device=device, dtype=torch.bfloat16)
    fused_add_rmsnorm_baseline(warm_x, warm_r, warm_w, 1e-6)
    torch.cuda.synchronize()
    assert_loaded_binary(force=True)

    workloads = json.loads((BENCH_DIR / "workloads.json").read_text())
    grid = workloads + edge_rows()
    rows = []
    pass_ok = True
    print(f"{'id':>56} {'B/O-x':>9} {'B/O-r':>9} {'C/B-x':>9} {'C/B-r':>9} {'C/O-x':>9} {'ok':>4} route")
    for i, workload in enumerate(grid):
        row, ok = check_row(workload, device, args.seed + i)
        pass_ok = pass_ok and ok
        rows.append(row)
        bo, cb, co = row["baseline_vs_oracle"], row["candidate_vs_baseline"], row["candidate_vs_oracle"]
        print(f"{row['id'][-56:]:>56} {bo['x']['max_abs']:9.2e} {bo['residual']['max_abs']:9.2e} "
              f"{cb['x']['max_abs']:9.2e} {cb['residual']['max_abs']:9.2e} {co['x']['max_abs']:9.2e} "
              f"{'PASS' if ok else 'FAIL':>4} {row['route']}")

    def print_probe(row, ok):
        label = "PASS" if ok else ("EXPECTED-FAIL" if row.get("expected_fail") else "FAIL")
        print(f"{row['id'][-56:]:>56} {'':>9} {'':>9} {'':>9} {'':>9} {'':>9} "
              f"{label:>14} {row['route']}")

    normal_probes = (strided_probe, guard_probe, stream_probe,
                     public_entry_fallback_probe, baseline_identity_probe,
                     state_pool_probe, alignment_cache_key_probe,
                     eps_scalar_type_probe, monkeypatch_rejected_probe,
                     version_arity_guard_probe, device_key_probe,
                     weight_numel_guard_necessity_probe)
    for probe in normal_probes:
        row, ok = probe(device, args.seed + 9999)
        pass_ok = pass_ok and ok
        rows.append(row)
        print_probe(row, ok)

    expected_fail_probes = (negative_no_residual_store_probe,
                            negative_rounded_residual_variance_probe,
                            negative_allocates_new_buffers_probe,
                            negative_mutates_weight_probe)
    expected_fail_ok = True
    for probe in expected_fail_probes:
        row, ok = probe(device, args.seed + 7777)
        # Expected-fail rows must FAIL the semantic checks.
        expected_fail_ok = expected_fail_ok and (not ok)
        rows.append(row)
        print_probe(row, ok)

    alias_rows, alias_ok = aliasing_probes(device, args.seed + 9999)
    for row in alias_rows:
        rows.append(row)
        print_probe(row, row["ok"])
    pass_ok = pass_ok and alias_ok

    binary_path = loaded_binary_path()
    meta = candidate_metadata()
    print(f"\nbaseline binary: {binary_path}")
    print(f"candidate metadata: {meta}")
    all_ok = pass_ok and expected_fail_ok
    report = {
        "task": TASK_ROOT.name,
        "baseline_kind": "binary_api",
        "baseline_binary": binary_path,
        "tolerance": {"atol": ATOL, "rtol": RTOL},
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(device),
        "candidate_metadata": meta,
        "all_ok": all_ok,
        "expected_fail_ok": expected_fail_ok,
        "rows": rows,
    }
    if args.json:
        args.json.write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(f"\nall_ok={all_ok}  rows={len(rows)}  expected_fail_ok={expected_fail_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
