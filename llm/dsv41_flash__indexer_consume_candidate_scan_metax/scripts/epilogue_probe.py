#!/usr/bin/env python3
"""Diagnose the installed wheel's consume epilogue against exact fp32 math.

The candidate kernel implements the planned DSV4.1-Flash epilogue: exact
int8/int32 dot, integer ReLU, fp32 weighted head sum inside four head quads,
TF32 rounding of each quad partial, fp32 cross-quad sum, then the KV scale.
This probe asks three separate questions on a GPU:

  1. does the candidate match its own emulation (kernel implements the plan)?
  2. does the plain-fp32 variant match an exact per-cell computation?
  3. does the installed ``deep_gemm.int8_mqa_logits`` match that exact math?

Question 3 is the important one: a wheel whose epilogue differs cannot serve
as the correctness oracle, regardless of which side is "more accurate". The
probe is NON-DEPLOY on C500: it never claims a Gate 1 promotion.

Usage:
    KDA_GPU_SLOT_ASSIGNED=1 KDA_GPU_ID=7 REMOTE_GPU_ID=7 \
    CUDA_VISIBLE_DEVICES=7 MACA_VISIBLE_DEVICES=7 KDA_EVIDENCE_CLASS=non_deploy \
    python -I scripts/epilogue_probe.py --out /tmp/epilogue_probe.json
"""
from __future__ import annotations

import argparse
import json
import re
import socket
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import torch

BENCH_DIR = Path(__file__).resolve().parent.parent / "bench"
TASK_DIR = BENCH_DIR.parent
sys.path.insert(0, str(BENCH_DIR))
sys.path.insert(0, str(TASK_DIR / "solution"))

import adapter  # noqa: E402
import candidate_scores  # noqa: E402
import compare_selected  # noqa: E402
import metax_gate  # noqa: E402
import result_schema  # noqa: E402

CELLS = 8


def _smi_versions() -> dict[str, str]:
    try:
        text = subprocess.check_output(
            ["mx-smi"], text=True, stderr=subprocess.STDOUT, timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return {}
    found = {}
    for key, pattern in (
        ("maca", r"MACA Version:\s*(\S+)"),
        ("driver", r"Kernel Mode Driver Version:\s*(\S+)"),
        ("mx_smi", r"MX-SMI\s+(\d+(?:\.\d+)*)"),
    ):
        match = re.search(pattern, text)
        if match:
            found[key] = match.group(1)
    return found


def _tf32_quad_sum(weighted: torch.Tensor) -> float:
    quads = weighted.reshape(4, weighted.shape[0] // 4).sum(dim=1)
    bits = quads.view(torch.int32)
    sign = bits & -2147483648
    mag = bits & 2147483647
    mag = (mag + 4095 + ((mag >> 13) & 1)) & -8192
    return float((sign | mag).view(torch.float32).sum().item())


def _exact_cell(inputs, meta, row: int, m: int) -> dict:
    block = int(meta["blocks"][row][m // 8])
    pos = block * 8 + (m % 8)
    q = inputs["q"][row].to(torch.int64)
    k = inputs["k_payload"][pos].to(torch.int64)
    acc = (q * k).sum(dim=-1)
    relu = acc.clamp(min=0).to(torch.float32)
    weighted = relu * inputs["w"][row].float()
    scale = float(inputs["k_scale"][pos])
    return {
        "row": row,
        "m": m,
        "pos": pos,
        "acc_sum": int(acc.sum()),
        "exact_fp32": float(weighted.sum().item()) * scale,
        "tf32_quad_emulated": _tf32_quad_sum(weighted) * scale,
    }


def _verdict(reference, candidate, valid, atol: float, rtol: float) -> dict:
    return compare_selected.compare_candidate_scores(
        reference.cpu(),
        candidate.cpu(),
        valid.cpu(),
        atol=atol,
        rtol=rtol,
        check_multiset=True,
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload-id", default="edge_partial_newest_block")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    physical_id = metax_gate.assert_device_identity()
    metax_gate.assert_idle(physical_id, "probe-start")
    if torch.cuda.device_count() != 1:
        raise SystemExit("pin exactly one GPU")
    torch.cuda.set_device(torch.device("cuda:0"))
    torch.set_grad_enabled(False)

    workload = next(
        row
        for row in json.loads((BENCH_DIR / "workloads.json").read_text())
        if row["id"] == args.workload_id
    )
    case = adapter.make_case(workload, device=torch.device("cuda:0"), seed=args.seed)
    inputs = case["inputs"]
    baseline = case["baseline_outputs"]
    candidate = case["candidate_outputs"]
    adapter.call_baseline(workload, inputs, baseline)
    meta = workload[adapter.GENERATED_KEY]
    reference, valid = adapter._gather_reference_chunk(
        meta, baseline, 0, baseline.shape[0]
    )

    outputs = {}
    for quad_tf32 in (True, False):
        out = torch.empty_like(candidate)
        candidate_scores.candidate_scores_int8(
            inputs["q"],
            inputs["w"],
            inputs["k_payload"],
            inputs["k_scale"],
            inputs["blocks"],
            inputs["lens"],
            inputs["lc"],
            out=out,
            quad_tf32=quad_tf32,
        )
        outputs[quad_tf32] = out.clone()

    verdicts = {
        "candidate_tf32_vs_gathered_baseline": _verdict(
            reference, outputs[True], valid, 0.15, 1e-3
        ),
        "candidate_plain_vs_gathered_baseline": _verdict(
            reference, outputs[False], valid, 0.15, 1e-3
        ),
    }

    cells = []
    for m in range(CELLS):
        cell = _exact_cell(inputs, meta, 0, m)
        pos = cell["pos"]
        cell["baseline"] = float(baseline[0, pos])
        cell["candidate_tf32"] = float(outputs[True][0, m])
        cell["candidate_plain"] = float(outputs[False][0, m])
        cells.append(cell)

    def max_abs(field: str, against: str) -> float:
        return max(abs(cell[field] - cell[against]) for cell in cells)

    sanity = {
        "candidate_tf32_matches_emulation_max_abs": max_abs(
            "candidate_tf32", "tf32_quad_emulated"
        ),
        "candidate_plain_matches_exact_max_abs": max_abs(
            "candidate_plain", "exact_fp32"
        ),
        "baseline_matches_exact_max_abs": max_abs("baseline", "exact_fp32"),
        "baseline_matches_candidate_plain_max_abs": max_abs(
            "baseline", "candidate_plain"
        ),
    }

    listing = subprocess.check_output(["mx-smi", "-L"], text=True, timeout=15)
    record = {
        "event": "epilogue_probe",
        "measurement_status": "gpu_measured",
        "gate_status": "PARTIAL",
        "task": result_schema.TASK,
        "host": socket.gethostname(),
        "command": " ".join(sys.argv),
        "evidence_class": "non_deploy",
        "gpu_arch": "C500",
        "physical_gpu_id": physical_id,
        "pci_bus_id": result_schema.pci_bus_id_from_listing(listing, physical_id),
        "gpu_uuid": result_schema.uuid_from_listing(listing, physical_id),
        "gpu": torch.cuda.get_device_name(0),
        "versions": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "triton": version("triton"),
            "deep_gemm": version("deep_gemm"),
            **_smi_versions(),
        },
        "workload": args.workload_id,
        "seed": args.seed,
        "tolerance": {"atol": 0.15, "rtol": 1e-3},
        "cells": cells,
        "sanity": sanity,
        "verdicts": verdicts,
        "idle_after": metax_gate.assert_idle(physical_id, "probe-end"),
        "note": (
            "NON-DEPLOY C500 diagnostic: separates kernel-vs-plan agreement "
            "from wheel-vs-exact-math agreement; not Gate 1 evidence"
        ),
    }
    args.out.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: record[k] for k in ("sanity", "verdicts")}, indent=1))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
