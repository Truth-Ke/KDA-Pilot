#!/usr/bin/env python3
"""Minimal runner artifact: one case through the candidate and the deployed arm.

The formal benchmark does not execute this file; it exists so the build stage
declares a concrete, hashable runner next to the source manifest.
"""

import argparse
import importlib.util
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from eval import cases  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", default=os.path.join(ROOT, "src/candidate.py"))
    ap.add_argument("--m", type=int, default=15)
    args = ap.parse_args()
    spec = importlib.util.spec_from_file_location("candidate_mod", args.candidate)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    case = cases.build_case(args.m)
    ok = mod.fused_qk_rope_store(
        case["q"], case["kv"], case["kv_weight"], cases.EPS,
        case["cos_sin"], case["positions"],
        case["swa_cache"], case["swa_loc"], case["page_size"])
    torch.cuda.synchronize()
    print("m", args.m, "guard_ok", ok, "q", tuple(case["q"].shape),
          case["q"].dtype)


if __name__ == "__main__":
    main()
