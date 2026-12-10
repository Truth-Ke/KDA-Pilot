"""Two-layer correctness for the MetaX dense bf16 linear (MCTlass candidate).

Layer 1: Baseline vs independent FP32 oracle  -> the baseline's error envelope.
Layer 2: Candidate vs Baseline, and Candidate vs oracle -> added drift.

The layers are reported separately and never merged into one number. Run this
BEFORE tuning and freeze the contract from its output.

Extra checks this task needs on top of the rmsnorm model:
  * BITWISE equality of the destination-passing baseline against the literal
    deployed call:  torch.mm(x, weight.t(), out=o)  ==  F.linear(x, weight).
    This is what licenses torch.mm(out=) as a binary/API baseline at all. It is
    torch.equal, not a tolerance -- a single differing bit fails the row.
  * device, stride/contiguity, input immutability, NaN/Inf.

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
from baseline.deployed_linear import (  # noqa: E402
    linear_baseline,
    deployed_reference,
    loaded_binary_path,
)
from solution.linear_mctlass import linear_candidate, supported  # noqa: E402

ATOL = 7e-2
RTOL = 2e-2


def oracle(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Independent FP32 reference: accumulate in fp32, round once to bf16.

    Deliberately does NOT reuse either the baseline or the candidate.
    """
    return (x.float() @ weight.float().t()).to(x.dtype)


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


def ulp_diag(a: torch.Tensor, b: torch.Tensor) -> dict:
    """Express the worst absolute difference in bf16 ulps of the reference value
    at that same element.

    Why this is here: the harness draws unit-variance randn inputs (as the
    rmsnorm model harness does), so a K-long dot product has magnitude ~sqrt(K)
    and the largest |out| reaches ~500 at K=12288. One bf16 ulp there is 2.0, so
    a raw max_abs of 2.0 is ONE representable step, not a large error. Reporting
    max_abs alone would be misleading in either direction. bf16 has 7 explicit
    mantissa bits, so ulp(x) = 2**(floor(log2|x|) - 7).
    """
    import math

    af, bf = a.float(), b.float()
    diff = (af - bf).abs().flatten()
    idx = int(diff.argmax())
    r = float(bf.flatten()[idx])
    d = float(diff[idx])
    if r == 0.0:
        return {"argmax_ref": r, "argmax_diff": d, "diff_in_ulps": None}
    ulp = 2.0 ** (math.floor(math.log2(abs(r))) - 7)
    return {"argmax_ref": r, "argmax_diff": d, "diff_in_ulps": d / ulp}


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
    bitwise_all_ok = True
    print(f"{'id':>52} {'B-vs-O':>10} {'C-vs-B':>10} {'C-vs-O':>10} "
          f"{'bitwise':>8} {'ok':>4} route")
    for i, workload in enumerate(workloads):
        case = adapter.make_case(workload, device=device, seed=args.seed + i)
        x, weight = case["inputs"]
        x_before, weight_before = x.clone(), weight.clone()

        ob = case["baseline_outputs"][0]
        oc = case["candidate_outputs"][0]
        ob.fill_(float("nan"))
        oc.fill_(float("nan"))

        linear_baseline(x, weight, ob)

        # --- bitwise licence check: deployed F.linear vs torch.mm(out=) ---
        deployed = deployed_reference(x, weight)
        bitwise_mm_eq_linear = bool(torch.equal(ob, deployed))
        bitwise_all_ok = bitwise_all_ok and bitwise_mm_eq_linear
        del deployed

        route = "mctlass" if supported(x, weight, oc) else "baseline-fallback"
        if route == "mctlass":
            linear_candidate(x, weight, oc)
        else:
            linear_baseline(x, weight, oc)
        torch.cuda.synchronize()

        ref = oracle(x, weight)
        e_bo = errors(ob, ref)
        e_cb = errors(oc, ob)
        e_co = errors(oc, ref)

        checks = {
            "baseline_bitwise_eq_deployed_linear": bitwise_mm_eq_linear,
            "candidate_vs_baseline_tol": within(oc, ob, ATOL, RTOL),
            "candidate_vs_oracle_tol": within(oc, ref, ATOL, RTOL),
            "shape": tuple(oc.shape) == tuple(ob.shape),
            "dtype": oc.dtype == ob.dtype,
            "device": oc.device == ob.device,
            "stride": oc.stride() == ob.stride(),
            "contiguous": oc.is_contiguous() == ob.is_contiguous(),
            "no_nan_inf": not (e_co["nan"] or e_co["inf"]),
            "x_unmutated": bool(torch.equal(x, x_before)),
            "weight_unmutated": bool(torch.equal(weight, weight_before)),
        }
        ok = all(checks.values())
        all_ok = all_ok and ok
        print(f"{workload['id'][-52:]:>52} {e_bo['max_abs']:10.2e} {e_cb['max_abs']:10.2e} "
              f"{e_co['max_abs']:10.2e} {'YES' if bitwise_mm_eq_linear else 'NO':>8} "
              f"{'PASS' if ok else 'FAIL':>4} {route}")
        rows.append({
            "id": workload["id"],
            "production": workload.get("production", True),
            "observed_calls": workload.get("observed_calls"),
            "warmup_calls": workload.get("warmup_calls"),
            "shape": {"M": x.shape[0], "N": weight.shape[0], "K": x.shape[1]},
            "route": route,
            "baseline_vs_oracle": e_bo,
            "candidate_vs_baseline": e_cb,
            "candidate_vs_oracle": e_co,
            "baseline_vs_oracle_ulp": ulp_diag(ob, ref),
            "candidate_vs_oracle_ulp": ulp_diag(oc, ref),
            "candidate_vs_baseline_ulp": ulp_diag(oc, ob),
            "checks": checks,
            "ok": ok,
        })
        del ref, ob, oc, x, weight, x_before, weight_before, case
        torch.cuda.empty_cache()

    binary_path = loaded_binary_path()
    print(f"\nbaseline binary: {binary_path}")
    print(f"bitwise torch.mm(out=) == F.linear on all rows: {bitwise_all_ok}")
    report = {
        "task": TASK_ROOT.name,
        "baseline_kind": "binary_api",
        "baseline_binary": binary_path,
        "baseline_call": "torch.mm(x, weight.t(), out=out)",
        "deployed_call": "torch.nn.functional.linear(x, weight)",
        "bitwise_mm_equals_linear_all_rows": bitwise_all_ok,
        "tolerance": {"atol": ATOL, "rtol": RTOL},
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(device),
        "all_ok": all_ok,
        "rows": rows,
    }
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n")
    for layer in ("baseline_vs_oracle_ulp", "candidate_vs_oracle_ulp", "candidate_vs_baseline_ulp"):
        u = [r[layer]["diff_in_ulps"] for r in rows if r[layer]["diff_in_ulps"] is not None]
        if u:
            print(f"{layer:28s} worst diff = {max(u):.2f} bf16 ulp (median {sorted(u)[len(u)//2]:.2f})")
    print(f"\nall_ok={all_ok}  rows={len(rows)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
