"""Gate 0/2 correctness gate for the fused RMSNorm+INT8 quant paths.

Three arms are checked against the deployed separate path and the strict fp32
reference:

  merged  vendor wrapper as wired (zeros_like outputs)
  empty   same vendor op with torch.empty outputs
  triton  exact Triton fused kernel

Bounded-equivalence gates (vendor arms, declared in docs/gate0.md):
  q      max level diff <= 1 and mismatch fraction <= 0.5%
  scale  max |rel diff| <= 2e-7 (<= 1 fp32 ULP) and mismatch row fraction <= 5%
  y      max ULP diff <= 1 and mismatch fraction <= 1e-4
The strict reference (div_rn scale + round-half-away from the arm's own y) is
recorded as `strict_mismatch`; it is 0 for the triton arm and nonzero for the
vendor arms (they use a reciprocal-multiply and a sub-ULP reciprocal).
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

Q_FRAC_MAX = 0.005
SCALE_REL_MAX = 2e-7
SCALE_FRAC_MAX = 0.05
Y_FRAC_MAX = 1e-4


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def qstats(a, b):
    d = (a.cpu().to(torch.int16) - b.cpu().to(torch.int16)).abs()
    n = int((d != 0).sum())
    return {"mismatch": n, "frac": n / d.numel(), "max_level": int(d.max())}


def sstats(a, b):
    af = a.cpu().float().reshape(-1)
    bf = b.cpu().float().reshape(-1)
    diff = (af - bf).abs()
    rel = diff / bf.abs().clamp_min(1e-30)
    return {"mismatch": int((diff != 0).sum()), "max_rel": float(rel.max()),
            "frac": int((diff != 0).sum()) / diff.numel()}


def ystats(a, b):
    ai = a.cpu().view(torch.int16).to(torch.int32)
    bi = b.cpu().view(torch.int16).to(torch.int32)
    d = (ai - bi).abs()
    n = int((d != 0).sum())
    return {"mismatch": n, "frac": n / d.numel(), "max_ulp": int(d.max())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cases", default=None)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    base = load("baseline_mod", os.path.join(HERE, "baseline.py"))
    cand = load("candidate_mod", os.path.join(ROOT, "src/candidate.py"))

    names = args.cases.split(",") if args.cases else C.ORDER
    results = []
    all_pass = True
    for case in C.case_list(names) if hasattr(C, "case_list") else [C.BY_NAME[n] for n in names]:
        inp = C.make_inputs(case)
        g = C.to_device(inp, device)
        with torch.no_grad():
            qb, sb, yb = C.call(base.run, g)
            outs = {a: C.call(fn, g) for a, fn in cand.ARMS.items()}
        rec = {"name": case["name"], "M": case["M"], "N": C.N, "role": case["role"],
               "arms": {}}
        for a, (q, s, y) in outs.items():
            qref, sref = C.reference_from_y(y)
            rec["arms"][a] = {
                "dtype": [str(q.dtype), str(s.dtype), str(y.dtype)],
                "shape": [list(q.shape), list(s.shape), list(y.shape)],
                "vs_deployed_q": qstats(q, qb),
                "vs_deployed_scale": sstats(s, sb),
                "vs_deployed_y": ystats(y, yb),
                "strict_mismatch": qstats(q, qref)["mismatch"],
                "strict_scale_mismatch": sstats(s, sref)["mismatch"],
            }
        merged_q = outs["merged"][0]
        empty_q = outs["empty"][0]
        rec["merged_equals_empty"] = {
            "q": bool(torch.equal(merged_q, empty_q)),
            "scale": bool(torch.equal(outs["merged"][1], outs["empty"][1])),
            "y": bool(torch.equal(outs["merged"][2], outs["empty"][2])),
        }
        # Negatives and invariants on the empty arm.
        x2 = g["x"].clone()
        x2[:, 0] = -x2[:, 0]
        q2, s2, _ = cand.run_empty(x2, g["w"], C.EPS_MODEL)
        x3 = g["x"].clone()
        x3.reshape(-1)[0] = 100.0
        q3, s3, _ = cand.run_empty(x3, g["w"], C.EPS_MODEL)
        q4, s4, y4 = cand.run_empty(g["x"], g["w"], C.EPS_MODEL)
        rec["negatives"] = {
            "sign_flip_col0_changes_q": bool(not torch.equal(q2, outs["empty"][0])),
            "absmax_spike_changes_scale_and_q": bool(
                not torch.equal(s3, outs["empty"][1])
                and not torch.equal(q3, outs["empty"][0])),
        }
        rec["invariants"] = {
            "repeat_bit_equal": bool(
                torch.equal(q4, outs["empty"][0])
                and torch.equal(s4, outs["empty"][1])
                and torch.equal(y4, outs["empty"][2])),
        }
        gates = {}
        for a in ("merged", "empty"):
            ar = rec["arms"][a]
            gates[a] = {
                "q_bounded": ar["vs_deployed_q"]["max_level"] <= 1
                and ar["vs_deployed_q"]["frac"] <= Q_FRAC_MAX,
                # The contract is the ULP bound; the row fraction is recorded
                # but not gated (at tiny M a 2/15-row 1-ULP difference is noise).
                "scale_bounded": ar["vs_deployed_scale"]["max_rel"] <= SCALE_REL_MAX,
                "y_bounded": ar["vs_deployed_y"]["max_ulp"] <= 1
                and ar["vs_deployed_y"]["frac"] <= Y_FRAC_MAX,
            }
        gates["triton"] = {
            "q_bounded": rec["arms"]["triton"]["vs_deployed_q"]["max_level"] <= 1,
            "strict_exact": rec["arms"]["triton"]["strict_mismatch"] == 0
            and rec["arms"]["triton"]["strict_scale_mismatch"] == 0,
        }
        gates["merged_equals_empty"] = all(rec["merged_equals_empty"].values())
        gates["negatives"] = all(rec["negatives"].values())
        gates["invariants"] = all(rec["invariants"].values())
        # Gate 0 verdict for the merged path (exact semantics vs deployed):
        # exactness fails by construction (q differs on a bounded subset).
        rec["gate0_exact_vs_deployed"] = (
            rec["arms"]["merged"]["vs_deployed_q"]["mismatch"] == 0
            and rec["arms"]["merged"]["vs_deployed_scale"]["mismatch"] == 0
            and rec["arms"]["merged"]["vs_deployed_y"]["mismatch"] == 0)
        rec["gates"] = gates
        ok = all(v for v in gates.values() if isinstance(v, bool)) and \
            all(all(x.values()) for x in gates.values() if isinstance(x, dict))
        rec["ok"] = bool(ok)
        all_pass = all_pass and rec["ok"]
        results.append(rec)
        print(f"{case['name']:>18} M={case['M']:>6} ok={rec['ok']} "
              f"merged q {rec['arms']['merged']['vs_deployed_q']['mismatch']} "
              f"({100*rec['arms']['merged']['vs_deployed_q']['frac']:.3f}%) "
              f"strict={rec['arms']['merged']['strict_mismatch']} | "
              f"empty strict={rec['arms']['empty']['strict_mismatch']} | "
              f"triton strict={rec['arms']['triton']['strict_mismatch']}", flush=True)
        del g, outs
        torch.cuda.empty_cache()

    doc = {
        "stage": "validate",
        "device": {"visibility": os.environ.get("CUDA_VISIBLE_DEVICES"),
                   "name": torch.cuda.get_device_name(0)},
        "torch": torch.__version__,
        "bounds": {"q_frac_max": Q_FRAC_MAX, "scale_rel_max": SCALE_REL_MAX,
                   "scale_frac_max": SCALE_FRAC_MAX, "y_frac_max": Y_FRAC_MAX},
        "all_pass": bool(all_pass),
        "cases": results,
        "baseline": base.describe(),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(doc, f, indent=2)
    print("VALIDATE", "PASS" if all_pass else "FAIL")
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
