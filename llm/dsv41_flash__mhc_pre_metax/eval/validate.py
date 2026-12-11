"""Generic correctness gate for the task harness.

It compares the candidate and the baseline against `src.cases.reference(inp)`.
A task may return one tensor or a tuple of tensors; `src.cases.OUTPUT_NAMES`
names the tuple elements.  Task-specific negatives/invariants live in
`src.cases.negatives(...)` / `src.cases.invariants(...)`.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from src import cases as C  # noqa: E402

ATOL = 1e-2
RTOL = 1e-2


def load_module(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def tolerance_for(name: str) -> dict:
    tol = getattr(C, "TOLERANCES", {}).get(name)
    if tol is None:
        return {"atol": ATOL, "rtol": RTOL}
    return {"atol": float(tol["atol"]), "rtol": float(tol["rtol"])}


def compare_one(got: torch.Tensor, exp: torch.Tensor, tol: dict | None = None) -> dict:
    tol = tol or {"atol": ATOL, "rtol": RTOL}
    atol, rtol = tol["atol"], tol["rtol"]
    a = got.detach().float().cpu().reshape(-1)
    e = exp.detach().float().cpu().reshape(-1)
    if a.numel() != e.numel():
        return {"pass": False, "error": f"numel {a.numel()} != {e.numel()}"}
    diff = (a - e).abs()
    denom = atol + rtol * e.abs()
    margin = (diff / denom).max().item()
    finite = bool(torch.isfinite(a).all() and torch.isfinite(e).all())
    cos = (
        float(torch.dot(a, e) / (a.norm() * e.norm() + 1e-30))
        if a.norm() > 0 and e.norm() > 0
        else 1.0
    )
    return {
        "pass": bool(finite and margin <= 1.0),
        "max_abs": diff.max().item(),
        "rmse": float(torch.sqrt(((a - e) ** 2).mean())),
        "cosine": cos,
        "normalized_margin": margin,
        "non_finite": int((~torch.isfinite(a)).sum().item()),
        "tolerance": dict(tol),
    }


def compare_any(got, exp) -> dict:
    names = tuple(getattr(C, "OUTPUT_NAMES", ("y",)))
    if isinstance(exp, (tuple, list)):
        if not isinstance(got, (tuple, list)) or len(got) != len(exp):
            return {"pass": False, "error": "candidate/reference arity mismatch"}
        parts = [
            compare_one(g, e, tolerance_for(n)) for g, e, n in zip(got, exp, names)
        ]
        margins = [p.get("normalized_margin", float("inf")) for p in parts]
        return {
            "pass": bool(all(p["pass"] for p in parts)),
            "normalized_margin": max(margins),
            "parts": {n: p for n, p in zip(names, parts)},
        }
    return compare_one(got, exp, tolerance_for(names[0]))


def tensor_snapshot(g: dict) -> dict:
    return {k: v.detach().clone() for k, v in g.items() if torch.is_tensor(v)}


def inputs_unchanged(g: dict, before: dict) -> bool:
    return all(torch.equal(g[k], v) for k, v in before.items())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", default="src/candidate.py")
    ap.add_argument("--run-id", default="run_dev_validate")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cases", default=None)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    cand_mod = load_module("candidate_mod", os.path.join(args.candidate))
    base_mod = load_module("baseline_mod", os.path.join(HERE, "baseline.py"))

    names = args.cases.split(",") if args.cases else C.ORDER
    rows = []
    all_pass = True
    baseline_pass = True

    for case in C.case_list(names):
        inp = C.make_inputs(case)
        ref = C.reference(inp)
        g = C.to_device(inp, device)
        before = tensor_snapshot(g)

        got = C.call(cand_mod.run, g)
        baseline_error = None
        try:
            base = C.call(base_mod.run, g)
        except Exception as exc:  # record, never hide
            base = None
            baseline_error = f"{type(exc).__name__}: {exc}"
        torch.cuda.synchronize()

        negatives = C.negatives(cand_mod, g, got) if hasattr(C, "negatives") else {}
        invariants = (
            C.invariants(cand_mod, g, got) if hasattr(C, "invariants") else {}
        )
        if base is not None:
            baseline_cmp = compare_any(base, ref)
        else:
            baseline_cmp = {"pass": False, "error": baseline_error}
        row = {
            "name": case["name"],
            "M": int(case["M"]),
            "candidate": compare_any(got, ref),
            "baseline": baseline_cmp,
            "inputs_unchanged": inputs_unchanged(g, before),
            "negatives": negatives,
            "invariants": invariants,
        }
        row["pass"] = bool(
            row["candidate"]["pass"]
            and row["inputs_unchanged"]
            and all(bool(v) for v in negatives.values())
            and all(bool(v) for v in invariants.values())
        )
        all_pass = all_pass and row["pass"]
        baseline_pass = baseline_pass and row["baseline"]["pass"]
        rows.append(row)
        base_margin = row["baseline"].get("normalized_margin")
        base_text = f"{base_margin:.3f}" if base_margin is not None else "ERR"
        print(
            f"{case['name']:>14} cand_margin={row['candidate']['normalized_margin']:.3f} "
            f"base_margin={base_text} "
            f"pass={row['pass']} negatives={negatives} invariants={invariants}"
        )

    doc = {
        "run_id": args.run_id,
        "pass": bool(all_pass),
        "baseline_golden_pass": bool(baseline_pass),
        "baseline_golden_failure": [
            {"name": r["name"], "error": r["baseline"].get("error")}
            for r in rows
            if r["baseline"].get("error")
        ],
        "cases": rows,
        "reference": "src/reference.py",
        "tolerances": {
            name: tolerance_for(name) for name in C.OUTPUT_NAMES
        },
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(doc, f, indent=2)
    print(
        "CORRECTNESS",
        "PASS" if all_pass else "FAIL",
        "baseline_golden",
        baseline_pass,
    )
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
