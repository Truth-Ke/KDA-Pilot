"""Two-layer correctness for MetaX RMSNorm.

Layer 1: Baseline vs independent FP32 oracle  -> the baseline's error envelope.
Layer 2: Candidate vs Baseline, and Candidate vs oracle -> added drift.

The layers are reported separately and never merged into one number. Run this
BEFORE tuning and freeze the contract from its output.

Also checks the properties the benchmark's default compare does not: device,
stride/contiguity, and that no input was mutated.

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

import adapter  # noqa: E402
from baseline.deployed_rmsnorm import rmsnorm_baseline, loaded_binary_path  # noqa: E402
from solution.rmsnorm_mctriton import rmsnorm_candidate, supported  # noqa: E402

ATOL = 7e-2
RTOL = 2e-2


def oracle(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w.float()).to(x.dtype)


def errors(a: torch.Tensor, b: torch.Tensor) -> dict:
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


def within(a: torch.Tensor, b: torch.Tensor, atol: float, rtol: float) -> bool:
    af, bf = a.float(), b.float()
    return bool(((af - bf).abs() <= atol + rtol * bf.abs()).all())


def _edge_case(name, x, w, eps, device, *, run_baseline=True, atol=ATOL, rtol=RTOL,
               out_c=None):
    """One contract edge row: candidate vs baseline and vs the fp32 oracle.

    ``run_baseline=False`` is used for the misaligned row: the deployed kernel
    hard-faults on a 16-byte-misaligned pointer (its vec_t<8> load assumes
    alignment), so only the independent oracle can be used there.
    """
    out_b = torch.full_like(x, float("nan")) if run_baseline else None
    out_c = torch.full_like(x, float("nan")) if out_c is None else out_c
    out_c.fill_(float("nan"))
    x_before, w_before = x.clone(), w.clone()
    route = "mctriton" if supported(x, w, out_c) else "baseline-fallback"
    if route == "mctriton":
        rmsnorm_candidate(x, w, eps, out_c)
    else:
        rmsnorm_baseline(x, w, eps, out_c)
    if run_baseline:
        rmsnorm_baseline(x, w, eps, out_b)
    torch.cuda.synchronize()
    ref = oracle(x, w, eps)

    e_cb = errors(out_c, out_b) if run_baseline else {"max_abs": None, "max_rel": None}
    e_co = errors(out_c, ref)
    checks = {
        "candidate_vs_baseline_tol": within(out_c, out_b, atol, rtol) if run_baseline else True,
        "candidate_vs_oracle_tol": within(out_c, ref, atol, rtol),
        "shape": tuple(out_c.shape) == tuple(x.shape),
        "dtype": out_c.dtype == x.dtype,
        "device": out_c.device == device,
        "no_nan_inf": not (e_co["nan"] or e_co["inf"]),
        "x_unmutated": bool(torch.equal(x, x_before)),
        "weight_unmutated": bool(torch.equal(w, w_before)),
    }
    ok = all(checks.values())
    print(f"{name:>52} {e_cb['max_abs'] if run_baseline else float('nan'):10.2e} "
          f"{e_co['max_abs']:10.2e} {'PASS' if ok else 'FAIL':>4} {route}")
    return {
        "id": name,
        "route": route,
        "baseline_available": run_baseline,
        "candidate_vs_baseline": e_cb,
        "candidate_vs_oracle": e_co,
        "checks": checks,
        "ok": ok,
    }


def edge_grid(device, seed):
    """Contract edge grid outside the frozen production workloads.

    Norm contract: rows {1, 2, 38, large} x hidden {512, 2048, captured 4096,
    6144}, bf16; plus the layouts the captured workload does not contain:
    row-strided (last dim contiguous, as the deployed AOT op requires),
    fp16, 3D, and a 16-byte-misaligned buffer.
    """
    gen = torch.Generator(device=device).manual_seed(seed)
    eps = 1e-6
    rows = []
    for M in (1, 2, 38, 4096):
        for N in (512, 2048, 4096, 6144):
            x = torch.randn(M, N, device=device, dtype=torch.bfloat16, generator=gen)
            w = torch.randn(N, device=device, dtype=torch.bfloat16, generator=gen)
            rows.append(_edge_case(f"edge_bf16_{M}x{N}", x, w, eps, device))
        # one fp16 row per M: candidate must fall back, baseline supports fp16
        N = 4096
        xh = torch.randn(M, N, device=device, dtype=torch.float16, generator=gen)
        wh = torch.randn(N, device=device, dtype=torch.float16, generator=gen)
        rows.append(_edge_case(f"edge_fp16_{M}x{N}", xh, wh, eps, device, atol=3e-3, rtol=3e-3))
        # row-strided view: last dim contiguous, row stride 2N
        base = torch.randn(2 * M, N, device=device, dtype=torch.bfloat16, generator=gen)
        xs = base[::2]
        ws = torch.randn(N, device=device, dtype=torch.bfloat16, generator=gen)
        rows.append(_edge_case(f"edge_strided_rows_{M}x{N}", xs, ws, eps, device))
        # 3D input: the deployed op flattens (B, H, D) to (B*H, D)
        x3 = torch.randn(M, 2, 2048, device=device, dtype=torch.bfloat16, generator=gen)
        w3 = torch.randn(2048, device=device, dtype=torch.bfloat16, generator=gen)
        rows.append(_edge_case(f"edge_3d_{M}x2x2048", x3, w3, eps, device))

    # 16-byte-misaligned buffer: candidate's scalar (alignment-agnostic) build.
    # The deployed kernel faults here, so only the oracle is used.
    M, N = 8, 4096
    big = torch.randn(M * N + 16, device=device, dtype=torch.bfloat16, generator=gen)
    xm = big[1 : 1 + M * N].view(M, N)
    wm = torch.randn(N, device=device, dtype=torch.bfloat16, generator=gen)
    big_out = torch.randn(M * N + 16, device=device, dtype=torch.bfloat16, generator=gen)
    out_m = big_out[1 : 1 + M * N].view(M, N)
    rows.append(_edge_case(f"edge_misaligned_{M}x{N}", xm, wm, eps, device,
                           run_baseline=False, out_c=out_m))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--json", type=Path)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.set_grad_enabled(False)

    workloads = json.loads((BENCH_DIR / "workloads.json").read_text())
    rows = []
    all_ok = True
    print(f"{'id':>52} {'B-vs-O':>10} {'C-vs-B':>10} {'C-vs-O':>10} {'ok':>4} route")
    for i, workload in enumerate(workloads):
        case = adapter.make_case(workload, device=device, seed=args.seed + i)
        x, w, eps = case["inputs"]
        x_before, w_before = x.clone(), w.clone()

        ob = case["baseline_outputs"][0]
        oc = case["candidate_outputs"][0]
        ob.fill_(float("nan"))
        oc.fill_(float("nan"))

        rmsnorm_baseline(x, w, eps, ob)
        route = "mctriton" if supported(x, w, oc) else "baseline-fallback"
        if route == "mctriton":
            rmsnorm_candidate(x, w, eps, oc)
        else:
            rmsnorm_baseline(x, w, eps, oc)
        torch.cuda.synchronize()

        ref = oracle(x, w, eps)
        e_bo = errors(ob, ref)
        e_cb = errors(oc, ob)
        e_co = errors(oc, ref)

        checks = {
            "candidate_vs_baseline_tol": within(oc, ob, ATOL, RTOL),
            "candidate_vs_oracle_tol": within(oc, ref, ATOL, RTOL),
            "shape": tuple(oc.shape) == tuple(ob.shape),
            "dtype": oc.dtype == ob.dtype,
            "device": oc.device == ob.device,
            "stride": oc.stride() == ob.stride(),
            "contiguous": oc.is_contiguous() == ob.is_contiguous(),
            "no_nan_inf": not (e_co["nan"] or e_co["inf"]),
            "x_unmutated": bool(torch.equal(x, x_before)),
            "weight_unmutated": bool(torch.equal(w, w_before)),
        }
        ok = all(checks.values())
        all_ok = all_ok and ok
        print(f"{workload['id'][-52:]:>52} {e_bo['max_abs']:10.2e} {e_cb['max_abs']:10.2e} "
              f"{e_co['max_abs']:10.2e} {'PASS' if ok else 'FAIL':>4} {route}")
        rows.append({
            "id": workload["id"],
            "observed_calls": workload.get("observed_calls"),
            "route": route,
            "baseline_vs_oracle": e_bo,
            "candidate_vs_baseline": e_cb,
            "candidate_vs_oracle": e_co,
            "checks": checks,
            "ok": ok,
        })

    # Contract edge grid (rows x hidden sizes, fp16, strided, 3D, misaligned).
    print("\n-- contract edge grid --")
    edge_rows = edge_grid(device, args.seed + 999)
    all_ok = all_ok and all(r["ok"] for r in edge_rows)

    # Read the loaded binary AFTER the baseline has run: the flashinfer AOT
    # module is loaded lazily on first call, so an earlier read sees nothing.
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
        "edge_rows": edge_rows,
    }
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nall_ok={all_ok}  rows={len(rows)}  edge_rows={len(edge_rows)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
