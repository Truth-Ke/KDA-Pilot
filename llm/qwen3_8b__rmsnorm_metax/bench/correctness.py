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

        # Dynamic bound (kda-pilot-detail L5271): passing the static tolerance
        # is not enough. A candidate whose drift is more than twice the
        # baseline's own oracle error plus a small floor is "in tolerance but
        # worse", and must fail. The floor is one bf16 ulp at the output scale,
        # so a bitwise-equal candidate is never penalised.
        # Gate candidate-vs-ORACLE. Gating candidate-vs-baseline would be
        # weaker: by the triangle inequality |c-o| <= |c-b| + |b-o|, so a
        # |c-b| <= 2|b-o| rule admits |c-o| up to 3|b-o|.
        ulp_floor = float(ob.float().abs().max()) * 2.0 ** -8
        dyn_limit = 2.0 * e_bo["max_abs"] + ulp_floor
        dynamic_ok = e_co["max_abs"] <= dyn_limit

        # Routing is itself a gate (L5272): a fallback row must be BITWISE
        # equal to the baseline, not merely close.
        fallback_bitwise = True if route != "baseline-fallback" else bool(torch.equal(oc, ob))

        checks = {
            "candidate_vs_baseline_tol": within(oc, ob, ATOL, RTOL),
            "dynamic_bound": dynamic_ok,
            "fallback_bitwise": fallback_bitwise,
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
            "dynamic_bound": {"limit": dyn_limit, "candidate_oracle_error": e_co["max_abs"],
                              "baseline_oracle_error": e_bo["max_abs"], "ulp_floor": ulp_floor},
            "checks": checks,
            "ok": ok,
        })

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
    }
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nall_ok={all_ok}  rows={len(rows)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())