#!/usr/bin/env python3
"""Per-shape candidate-vs-FP32-reference and repeatability diagnostics."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys

import torch


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def max_abs(a, b):
    if a.shape != b.shape:
        return None
    return float((a.float() - b.float()).abs().max().item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", default="src/candidate.py")
    ap.add_argument("--shapes", default="1,2,3,4,5,6,7,8,10,12,14,15")
    ap.add_argument("--out", default="runs/run_dev_diag/diag.json")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, root)
    torch.cuda.set_device(torch.device(args.device))
    device = torch.device(args.device)

    from src import cases as C
    from src import reference as R

    cand = load_module("candidate_mod", os.path.join(root, args.candidate))

    results = {}
    for M in [int(x) for x in args.shapes.split(",")]:
        case = {"name": f"m{M}", "M": M, "seed": 400 + M, "weight": 1.0}
        inp_cpu = C.make_inputs(case)
        g = C.to_device(inp_cpu, device)

        # one clean call, twice, for repeatability
        out1 = C.call(cand.run, g)
        out2 = C.call(cand.run, g)
        torch.cuda.synchronize()

        # graph capture + replay, twice
        cap_out = None
        gcap = None
        try:
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr):
                cap_out = C.call(cand.run, g)
            gr.replay()
            torch.cuda.synchronize()
            rep1 = tuple(t.detach().clone() for t in cap_out)
            gr.replay()
            torch.cuda.synchronize()
            rep2 = tuple(t.detach().clone() for t in cap_out)
            gcap = {
                "replay_repeat_bit_equal": all(
                    bool(torch.equal(a, b)) for a, b in zip(rep1, rep2)
                ),
                "eager_vs_graph_max_abs": {
                    n: max_abs(a.detach(), b)
                    for n, a, b in zip(C.OUTPUT_NAMES, out1, rep1)
                },
            }
            del gr
        except Exception as exc:
            gcap = {"error": f"{type(exc).__name__}: {exc}"}

        ref = C.reference(inp_cpu)

        def cmp_out(name, a, b):
            a = a.detach().cpu()
            if name == "post":
                a = a.reshape(b.shape)
            return max_abs(a, b)

        rec = {
            "M": M,
            "repeat_bit_equal": all(
                bool(torch.equal(a.detach(), b.detach()))
                for a, b in zip(out1, out2)
            ),
            "candidate_vs_reference_max_abs": {
                n: cmp_out(n, a, b)
                for n, a, b in zip(C.OUTPUT_NAMES, out1, ref)
            },
            "graph": gcap,
        }
        # deployed plain on the same inputs (recorded, may differ by design)
        try:
            from eval import deployed as D

            dep = D.mhc_pre_plain(
                g["residual"], g["fn"], g["hc_scale"], g["hc_base"],
                g["rms_eps"], g["hc_pre_eps"], g["hc_sinkhorn_eps"],
                g["hc_post_mult_value"], g["sinkhorn_repeat"],
                norm_weight=g["norm_weight"], norm_eps=g["norm_eps"],
            )
            rec["deployed_plain_vs_reference_max_abs"] = {
                n: cmp_out(n, a, b)
                for n, a, b in zip(C.OUTPUT_NAMES, dep, ref)
            }
            rec["candidate_vs_deployed_plain_max_abs"] = {
                n: max_abs(a.detach(), b.detach())
                for n, a, b in zip(C.OUTPUT_NAMES, out1, dep)
            }
        except Exception as exc:
            rec["deployed_plain_error"] = f"{type(exc).__name__}: {exc}"
        results[str(M)] = rec
        print(
            f"M={M:<3} repeat={rec['repeat_bit_equal']} "
            f"cand_vs_ref={rec['candidate_vs_reference_max_abs']} "
            f"graph={rec['graph']}",
            flush=True,
        )
        del g, out1, out2, ref, cap_out
        torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(results, open(args.out, "w"), indent=2)
    print("WROTE", args.out)


if __name__ == "__main__":
    raise SystemExit(main())
