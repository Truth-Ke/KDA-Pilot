#!/usr/bin/env python3
"""Minimal runner artifact: load the candidate and execute one case.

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

from src import cases as C  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", default=os.path.join(ROOT, "src/candidate.py"))
    ap.add_argument("--case", default="decode_main")
    args = ap.parse_args()
    spec = importlib.util.spec_from_file_location("candidate_mod", args.candidate)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    case = C.BY_NAME[args.case]
    g = C.to_device(C.make_inputs(case), torch.device("cuda:0"))
    xq, scale = C.call(mod.run, g)
    torch.cuda.synchronize()
    print(args.case, tuple(xq.shape), xq.dtype, tuple(scale.shape), scale.dtype)


if __name__ == "__main__":
    main()
