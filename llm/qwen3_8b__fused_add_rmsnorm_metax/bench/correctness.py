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
aliasing and strided probes. Baseline and candidate run on SEPARATE copies of
the same initial state, as the in-place contract requires.

Poisoning note: for an in-place operator the output buffers ARE the input
buffers, so NaN-poisoning them would destroy the fresh initial state. The
skipped-launch gate is instead: (a) a comparator self-test proving raw
unmutated input state is REJECTED against mutated buffers, and (b) explicit
mutation checks (x and residual must both change; residual must equal
bf16(x0+r0) bit-exactly).

    python bench/correctness.py [--device cuda:0] [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

TASK_ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = Path(__file__).resolve().parent
for p in (str(TASK_ROOT), str(BENCH_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from baseline.deployed_fused_add_rmsnorm import (  # noqa: E402
    fused_add_rmsnorm_baseline, loaded_binary_path,
)
from solution.fused_add_rmsnorm_mctriton import (  # noqa: E402
    fused_add_rmsnorm_candidate, supported,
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
    {1, 2, 38, large captured M}; 1 and 8192 are already captured)."""
    def row(rid, M, eps=1e-6):
        meta_x = {"dtype": "torch.bfloat16", "is_contiguous": True, "kind": "tensor",
                  "shape": [M, 4096], "storage_offset": 0, "stride": [4096, 1]}
        meta_w = {"dtype": "torch.bfloat16", "is_contiguous": True, "kind": "tensor",
                  "shape": [4096], "storage_offset": 0, "stride": [1]}
        return {"id": rid, "production": False, "scenario": "edge_contract",
                "function": "sglang.srt.layers.layernorm.fused_add_rmsnorm",
                "tensors": {"arg.0": meta_x, "arg.1": dict(meta_x), "arg.2": meta_w},
                "args": [meta_x, dict(meta_x), meta_w, eps], "kwargs": {}, "result": None,
                "observed_calls": 0, "warmup_calls": 0}
    return [
        row("edge__rows2__2x4096", 2),
        row("edge__rows38__38x4096", 38),
        row("edge__eps1e-5__38x4096", 38, eps=1e-5),
    ]


def check_row(workload, device, seed):
    tensors = workload["tensors"]
    xm, rm, wm = tensors["arg.0"], tensors["arg.1"], tensors["arg.2"]
    eps = float(workload["args"][3])
    M, N = xm["shape"]
    gen = torch.Generator(device=device).manual_seed(seed)
    x0 = torch.randn(xm["shape"], device=device, dtype=torch.bfloat16, generator=gen)
    r0 = torch.randn(rm["shape"], device=device, dtype=torch.bfloat16, generator=gen)
    w = torch.randn(wm["shape"], device=device, dtype=torch.bfloat16, generator=gen)
    w_before = w.clone()

    # Separate copies per side: in-place kernels must not share initial state.
    xb, rb = x0.clone(), r0.clone()
    xc, rc = x0.clone(), r0.clone()

    fused_add_rmsnorm_baseline(xb, rb, w, eps)
    route = "mctriton" if supported(xc, rc, w) else "baseline-fallback"
    if route == "mctriton":
        fused_add_rmsnorm_candidate(xc, rc, w, eps)
    else:
        fused_add_rmsnorm_baseline(xc, rc, w, eps)
    torch.cuda.synchronize()

    ox, orr = oracle(x0, r0, w, eps)
    e_bo_x, e_bo_r = errors(xb, ox), errors(rb, orr)
    e_cb_x, e_cb_r = errors(xc, xb), errors(rc, rb)
    e_co_x, e_co_r = errors(xc, ox), errors(rc, orr)

    res_exact = (x0.float() + r0.float()).to(torch.bfloat16)
    checks = {
        "x_vs_baseline_tol": within(xc, xb, ATOL, RTOL),
        "x_vs_oracle_tol": within(xc, ox, ATOL, RTOL),
        "residual_vs_baseline_tol": within(rc, rb, ATOL, RTOL),
        "residual_vs_oracle_tol": within(rc, orr, ATOL, RTOL),
        "residual_baseline_bitexact": bool(torch.equal(rb, res_exact)),
        "residual_candidate_bitexact": bool(torch.equal(rc, res_exact)),
        "x_shape": tuple(xc.shape) == tuple(xb.shape) == (M, N),
        "residual_shape": tuple(rc.shape) == tuple(rb.shape) == (M, N),
        "x_dtype": xc.dtype == xb.dtype == torch.bfloat16,
        "residual_dtype": rc.dtype == rb.dtype == torch.bfloat16,
        "device": xc.device == xb.device == rc.device == rb.device == device,
        "x_stride": xc.stride() == xb.stride(),
        "residual_stride": rc.stride() == rb.stride(),
        "contiguous": xc.is_contiguous() == xb.is_contiguous()
                      and rc.is_contiguous() == rb.is_contiguous(),
        "no_nan_inf": not (e_co_x["nan"] or e_co_x["inf"] or e_co_r["nan"] or e_co_r["inf"]),
        "x_mutated": not torch.equal(xc, x0),
        "residual_mutated": not torch.equal(rc, r0),
        "weight_unmutated_baseline": bool(torch.equal(w, w_before)),
    }
    ok = all(checks.values())
    return {
        "id": workload["id"],
        "observed_calls": workload.get("observed_calls"),
        "production": workload.get("production", False),
        "route": route,
        "baseline_vs_oracle": {"x": e_bo_x, "residual": e_bo_r},
        "candidate_vs_baseline": {"x": e_cb_x, "residual": e_cb_r},
        "candidate_vs_oracle": {"x": e_co_x, "residual": e_co_r},
        "checks": checks,
        "ok": ok,
    }, ok


def aliasing_probe(device, seed):
    """x IS residual (exact alias). The deployed kernel loads the row before
    either store, so the final buffer must be norm(2x)*w; the candidate must
    agree. (Partial overlap is a race in both implementations and never occurs
    in the captured deployment.)"""
    gen = torch.Generator(device=device).manual_seed(seed)
    x0 = torch.randn(4, 4096, device=device, dtype=torch.bfloat16, generator=gen)
    w = torch.randn(4096, device=device, dtype=torch.bfloat16, generator=gen)
    xb, xc = x0.clone(), x0.clone()
    fused_add_rmsnorm_baseline(xb, xb, w, 1e-6)
    route = "mctriton" if supported(xc, xc, w) else "baseline-fallback"
    if route == "mctriton":
        fused_add_rmsnorm_candidate(xc, xc, w, 1e-6)
    else:
        fused_add_rmsnorm_baseline(xc, xc, w, 1e-6)
    torch.cuda.synchronize()
    s = x0.float() * 2.0
    ox = (s * torch.rsqrt(s.pow(2).mean(-1, keepdim=True) + 1e-6) * w.float()).to(torch.bfloat16)
    ok = within(xc, xb, ATOL, RTOL) and within(xc, ox, ATOL, RTOL)
    return {
        "id": "probe__alias_x_is_residual__4x4096", "route": route,
        "candidate_vs_baseline": errors(xc, xb),
        "candidate_vs_oracle_norm2x": errors(xc, ox),
        "ok": ok,
    }, ok


def strided_probe(device, seed):
    """Non-contiguous rows (stride (8192,1) views). The deployed baseline
    accepts them; the candidate guard must fall back and match exactly."""
    gen = torch.Generator(device=device).manual_seed(seed)
    big_b = torch.randn(8, 8192, device=device, dtype=torch.bfloat16, generator=gen)
    big_c = big_b.clone()
    w = torch.randn(4096, device=device, dtype=torch.bfloat16, generator=gen)
    xb, rb = big_b[:, :4096], big_b[:, 4096:]
    xc, rc = big_c[:, :4096], big_c[:, 4096:]
    x0, r0 = xb.clone(), rb.clone()
    fused_add_rmsnorm_baseline(xb, rb, w, 1e-6)
    route = "mctriton" if supported(xc, rc, w) else "baseline-fallback"
    if route == "mctriton":
        fused_add_rmsnorm_candidate(xc, rc, w, 1e-6)
    else:
        fused_add_rmsnorm_baseline(xc, rc, w, 1e-6)
    torch.cuda.synchronize()
    ox, orr = oracle(x0, r0, w, 1e-6)
    ok = (within(xc, xb, ATOL, RTOL) and within(rc, rb, ATOL, RTOL)
          and within(xc, ox, ATOL, RTOL) and within(rc, orr, ATOL, RTOL)
          and xc.stride() == xb.stride() and route == "baseline-fallback")
    return {
        "id": "probe__strided_rows__8x4096_stride8192", "route": route,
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
    skip_self_test(device)

    workloads = json.loads((BENCH_DIR / "workloads.json").read_text())
    grid = workloads + edge_rows()
    rows = []
    all_ok = True
    print(f"{'id':>56} {'B/O-x':>9} {'B/O-r':>9} {'C/B-x':>9} {'C/B-r':>9} {'C/O-x':>9} {'ok':>4} route")
    for i, workload in enumerate(grid):
        row, ok = check_row(workload, device, args.seed + i)
        all_ok = all_ok and ok
        rows.append(row)
        bo, cb, co = row["baseline_vs_oracle"], row["candidate_vs_baseline"], row["candidate_vs_oracle"]
        print(f"{row['id'][-56:]:>56} {bo['x']['max_abs']:9.2e} {bo['residual']['max_abs']:9.2e} "
              f"{cb['x']['max_abs']:9.2e} {cb['residual']['max_abs']:9.2e} {co['x']['max_abs']:9.2e} "
              f"{'PASS' if ok else 'FAIL':>4} {row['route']}")

    for probe in (aliasing_probe, strided_probe):
        row, ok = probe(device, args.seed + 9999)
        all_ok = all_ok and ok
        rows.append(row)
        print(f"{row['id'][-56:]:>56} {'':>9} {'':>9} {'':>9} {'':>9} {'':>9} "
              f"{'PASS' if ok else 'FAIL':>4} {row['route']}")

    # Read the loaded binary AFTER the baseline has run: the AOT module is
    # loaded lazily on first call, so an earlier read sees nothing.
    binary_path = loaded_binary_path()
    print(f"\nbaseline binary: {binary_path}")
    report = {
        "task": TASK_ROOT.name,
        "baseline_kind": "binary_api",
        "baseline_binary": binary_path,
        "tolerance": {"atol": ATOL, "rtol": RTOL},
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(device),
        "all_ok": all_ok,
        "rows": rows,
    }
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nall_ok={all_ok}  rows={len(rows)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
