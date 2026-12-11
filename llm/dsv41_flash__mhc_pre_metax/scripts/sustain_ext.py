#!/usr/bin/env python3
"""Sustained epilogue-arm loop for mx-smi sampling (HBM bandwidth, AP usage).

Runs the full arm (vendor projection + our epilogue) at one shape for a wall
duration so `mx-smi --show-hbm-bandwidth --show-usage --show-ap-usage` can be
sampled concurrently from another shell.  Prints device-side per-call time and
the arm's achieved byte rate.
"""

from __future__ import annotations

import argparse
import ctypes
import importlib.util
import json
import os
import sys
import time

import torch


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", default="src/mhc_pre_ext.py")
    ap.add_argument("--shape", type=int, default=4096)
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--mode", default="int8")
    ap.add_argument("--epilogue-only", action="store_true",
                    help="call the epilogue kernel directly, skipping the "
                         "vendor projection GEMM")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, root)
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    ext = load_module("mhc_ext_mod", os.path.join(root, args.candidate))
    if not ext.available():
        raise SystemExit(f"missing {ext._LIB_PATH}")

    M = args.shape
    H, HC, K = 5120, 4, 20480
    g = torch.Generator(device=device).manual_seed(9000 + M)
    residual = torch.randn(M, HC, H, generator=g, device=device).to(
        torch.bfloat16).contiguous()
    fn = (torch.randn(24, K, generator=g, device=device) * 0.02).float().contiguous()
    hc_scale = torch.ones(3, dtype=torch.float32, device=device)
    hc_base = torch.zeros(24, dtype=torch.float32, device=device)
    nw = ((torch.randn(H, generator=g, device=device) * 0.02 + 1.0)
          .to(torch.bfloat16).contiguous())
    pre_in = (torch.rand(M, HC, generator=g, device=device) * 0.8 + 0.1
              ).float().contiguous()
    pre_out = torch.empty_like(pre_in)

    if args.epilogue_only:
        part_mix = torch.zeros(16, M, 24, dtype=torch.float32, device=device)
        part_sq = torch.zeros(16, M, dtype=torch.float32, device=device)
        post = torch.empty(M, 4, dtype=torch.float32, device=device)
        comb = torch.empty(M, 16, dtype=torch.float32, device=device)
        rows = torch.empty(M, H, dtype=torch.bfloat16, device=device)
        xq = torch.empty(M, H, dtype=torch.int8, device=device)
        scale = torch.empty(M, dtype=torch.float32, device=device)
        packed = torch.empty(M, ext.PACKED_ROW_BYTES, dtype=torch.int8,
                             device=device)
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        lib = ext._lib()
        qmode = 1 if args.mode == "int8" else 2

        def call():
            lib.mhc_pre_epilogue_launch(
                ext._ptr(post), ext._ptr(comb), ext._ptr(rows), ext._ptr(xq),
                ext._ptr(scale), ext._ptr(packed), ext._ptr(pre_out),
                ext._ptr(part_mix), ext._ptr(part_sq), ext._ptr(hc_scale),
                ext._ptr(hc_base), ext._ptr(residual), ext._ptr(pre_in),
                ext._ptr(nw), int(M), 16, 1e-6, 1e-6, 1e-6, 2.0, 1e-6,
                qmode, stream)
    else:
        def call():
            return ext.mhc_pre_candidate_ext(
                residual=residual, fn=fn, hc_scale=hc_scale, hc_base=hc_base,
                rms_eps=1e-6, hc_pre_eps=1e-6, hc_sinkhorn_eps=1e-6,
                hc_post_mult_value=2.0, sinkhorn_repeat=20,
                norm_weight=nw, norm_eps=1e-6,
                pre_mix_in=pre_in, pre_mix_out=pre_out,
                quant_mode=args.mode,
            )

    for _ in range(10):
        call()
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    t_wall = time.time()
    calls = 0
    start.record()
    while time.time() - t_wall < args.seconds:
        for _ in range(20):
            call()
        calls += 20
    end.record()
    torch.cuda.synchronize()
    wall = time.time() - t_wall
    dev_ms = start.elapsed_time(end)
    per_call_us = dev_ms * 1000.0 / calls
    epi_bytes = M * 58032
    arm_bytes = M * 83000  # projection redundant residual read + epilogue
    rec = {
        "M": M, "mode": args.mode, "epilogue_only": args.epilogue_only,
        "calls": calls, "wall_s": wall,
        "device_us_per_call": per_call_us,
        "epilogue_bytes_per_call": epi_bytes,
    }
    if args.epilogue_only:
        rec["epilogue_kernel_GBps"] = epi_bytes / (per_call_us * 1e-6) / 1e9
    else:
        rec["arm_bytes_per_call_est"] = arm_bytes
        rec["arm_GBps_est"] = arm_bytes / (per_call_us * 1e-6) / 1e9
    print(json.dumps(rec, indent=1), flush=True)
    if args.out:
        json.dump(rec, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    raise SystemExit(main())
