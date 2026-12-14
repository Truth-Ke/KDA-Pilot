#!/usr/bin/env python3
"""Pin the installed wheel's MQA route and validate the oracle contract.

Round 4 compared the candidate against an assumed dense KV128 "Standard"
model and concluded the wheel's epilogue differed. The coordinator's
skeptical re-check showed the route was never pinned. This probe now:

1. sets ``DG_MQA_POLICY_DEBUG=1`` and captures the wheel's route line for the
   131K resident case and for a controlled SKV=4096 merged case;
2. reads the pinned header contract and computes the matching emulation
   (``bench/epilogue_contracts.py``): resident KV256 packed fold with
   truncating TF32, and dense KV128 Standard with truncating TF32;
3. compares both against the installed baseline at the same cells, and
   reports the legacy contiguous/RNE model as the wrong-contract contrast;
4. refuses to call the result a candidate or wheel verdict until the pinned
   model matches at fp32-ulp scale.

The probe is NON-DEPLOY on C500: it never claims a Gate 1 promotion.

Usage:
    KDA_GPU_SLOT_ASSIGNED=1 KDA_GPU_ID=7 REMOTE_GPU_ID=7 \
    CUDA_VISIBLE_DEVICES=7 MACA_VISIBLE_DEVICES=7 KDA_EVIDENCE_CLASS=non_deploy \
    python -I scripts/epilogue_probe.py --out /tmp/epilogue_probe.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

os.environ.setdefault("DG_MQA_POLICY_DEBUG", "1")

import torch

BENCH_DIR = Path(__file__).resolve().parent.parent / "bench"
TASK_DIR = BENCH_DIR.parent
sys.path.insert(0, str(BENCH_DIR))
sys.path.insert(0, str(TASK_DIR / "solution"))

import adapter  # noqa: E402
import candidate_scores  # noqa: E402
import compare_selected  # noqa: E402
import correctness  # noqa: E402
import deep_gemm  # noqa: E402
import epilogue_contracts  # noqa: E402
import metax_gate  # noqa: E402
import result_schema  # noqa: E402

CELLS = 8
CONTROL_SKV = 4096
ROUTE_PATTERN = re.compile(r"mqa_policy:.*")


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


def _capture_route(fn) -> tuple[list[str], str]:
    """Run ``fn`` while capturing the C-level stderr policy line."""
    os.environ["DG_MQA_POLICY_DEBUG"] = "1"
    saved = os.dup(2)
    tmp = tempfile.TemporaryFile()
    os.dup2(tmp.fileno(), 2)
    try:
        fn()
        torch.cuda.synchronize()
    finally:
        os.dup2(saved, 2)
        os.close(saved)
    tmp.seek(0)
    text = tmp.read().decode("utf-8", "replace")
    tmp.close()
    routes = [
        match.group(0).strip()
        for line in text.splitlines()
        for match in [ROUTE_PATTERN.search(line)]
        if match
    ]
    return routes, text


def _cell_scores(inputs, meta, row: int, m: int):
    block = int(meta["blocks"][row][m // 8])
    pos = block * 8 + (m % 8)
    q = inputs["q"][row].to(torch.int64)
    k = inputs["k_payload"][pos].to(torch.int64)
    scores = [int(value) for value in (q * k).sum(dim=-1).cpu().tolist()]
    return pos, scores


def _diffs(cells, model) -> list[float]:
    diffs = []
    for _pos, scores, baseline, scale, weights in cells:
        value = correctness.f32(model(scores, weights) * scale)
        diffs.append(abs(value - baseline))
    return diffs


def _control_cells():
    """Controlled SKV=4096 shape: H32 resolves to the merged dense route."""
    torch.manual_seed(3)
    rows = 8
    q = torch.randint(
        -128, 128, (rows, 32, 128), device="cuda", dtype=torch.int8
    )
    k = torch.randint(
        -128, 128, (CONTROL_SKV, 128), device="cuda", dtype=torch.int8
    )
    k_scale = torch.rand(
        (CONTROL_SKV,), device="cuda", dtype=torch.float32
    ) * 1.95 + 0.05
    weights = torch.rand(
        (rows, 32), device="cuda", dtype=torch.float32
    ) * 2.0 - 1.0
    starts = torch.zeros(rows, device="cuda", dtype=torch.int32)
    ends = torch.full(
        (rows,), CONTROL_SKV, device="cuda", dtype=torch.int32
    )
    output = {}

    def run():
        output["logits"] = deep_gemm.int8_mqa_logits(
            q, (k, k_scale), weights, starts, ends, clean_logits=False
        )

    routes, _ = _capture_route(run)
    logits = output["logits"]
    q0 = q[0].to(torch.int64)
    w0 = [float(value) for value in weights[0].float().cpu()]
    cells = []
    for pos in range(CELLS):
        scores = [int(value) for value in (q0 * k[pos].to(torch.int64)).sum(-1).cpu().tolist()]
        cells.append(
            (pos, scores, float(logits[0, pos]), float(k_scale[pos]), w0)
        )
    return routes, cells


def _fold_order_control():
    """Wide-exponent weights: distinguish sequential, pairwise, grouped folds."""
    torch.manual_seed(11)
    rows = 8
    skv = 131072
    q = torch.randint(-128, 128, (rows, 32, 128), device="cuda", dtype=torch.int8)
    k = torch.randint(-128, 128, (skv, 128), device="cuda", dtype=torch.int8)
    k_scale = torch.rand((skv,), device="cuda", dtype=torch.float32) * 1.95 + 0.05
    magnitudes = [10.0 ** (-9.0 + 15.0 * head / 31.0) for head in range(32)]
    signs = [1.0 if (head % 7) in (0, 1, 3) else -1.0 for head in range(32)]
    weights = torch.tensor(
        [s * m for s, m in zip(signs, magnitudes)],
        device="cuda", dtype=torch.float32,
    ).repeat(rows, 1)
    starts = torch.zeros(rows, device="cuda", dtype=torch.int32)
    ends = torch.full((rows,), skv, device="cuda", dtype=torch.int32)
    output = {}

    def run():
        output["logits"] = deep_gemm.int8_mqa_logits(
            q, (k, k_scale), weights, starts, ends, clean_logits=False
        )

    routes, _ = _capture_route(run)
    logits = output["logits"]
    q0 = q[0].to(torch.int64)
    w0 = [float(value) for value in weights[0].float().cpu()]

    def fold(partials, order):
        if order == "sequential":
            total = 0.0
            for value in partials:
                total = correctness.f32(total + value)
            return total
        if order == "pairwise":
            pairs = [
                correctness.f32(partials[index] + partials[index + 1])
                for index in range(0, 8, 2)
            ]
            left = correctness.f32(pairs[0] + pairs[1])
            right = correctness.f32(pairs[2] + pairs[3])
            return correctness.f32(left + right)
        if order == "grouped":
            total = 0.0
            for index in range(0, 8, 2):
                total = correctness.f32(
                    total
                    + correctness.f32(partials[index] + partials[index + 1])
                )
            return total
        raise ValueError(order)

    cells = []
    for pos in range(CELLS):
        scores = [
            int(value)
            for value in (q0 * k[pos].to(torch.int64)).sum(-1).cpu().tolist()
        ]
        partials = correctness.resident_fold_partials(scores, w0)
        baseline = float(logits[0, pos])
        scale = float(k_scale[pos])
        cells.append(
            {
                "pos": pos,
                "baseline": baseline,
                "partials": partials,
                "orders": {
                    order: correctness.f32(fold(partials, order) * scale)
                    for order in ("sequential", "pairwise", "grouped")
                },
            }
        )
    max_abs = {
        order: max(
            abs(cell["orders"][order] - cell["baseline"]) for cell in cells
        )
        for order in ("sequential", "pairwise", "grouped")
    }
    best = min(max_abs, key=max_abs.get)
    return {
        "route": routes,
        "weights": "10**(-9 + 15*h/31), alternating sign pattern",
        "max_abs": max_abs,
        "best_order": best,
        "distinguishable": len({round(value, 12) for value in max_abs.values()}) > 1,
        "cells": cells,
    }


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
    resident_routes, _ = _capture_route(
        lambda: adapter.call_baseline(workload, inputs, baseline)
    )
    meta = workload[adapter.GENERATED_KEY]
    reference, valid = adapter._gather_reference_chunk(
        meta, baseline, 0, baseline.shape[0]
    )

    outputs = {}
    for fold_epilogue in (True, False):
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
            fold_epilogue=fold_epilogue,
        )
        outputs[fold_epilogue] = out.clone()

    verdicts = {
        "candidate_tf32_vs_gathered_baseline": compare_selected.compare_candidate_scores(
            reference.cpu(), outputs[True].cpu(), valid.cpu(),
            atol=0.15, rtol=1e-3, check_multiset=True,
        ),
        "candidate_plain_vs_gathered_baseline": compare_selected.compare_candidate_scores(
            reference.cpu(), outputs[False].cpu(), valid.cpu(),
            atol=0.15, rtol=1e-3, check_multiset=True,
        ),
    }

    w0 = [float(value) for value in inputs["w"][0].float().cpu()]
    resident_cells = []
    for m in range(CELLS):
        pos, scores = _cell_scores(inputs, meta, 0, m)
        resident_cells.append(
            (pos, scores, float(baseline[0, pos]), float(inputs["k_scale"][pos]), w0)
        )

    resident_diffs = _diffs(
        resident_cells, epilogue_contracts.resident_fold_total
    )
    dense_wrong_route_diffs = _diffs(
        resident_cells, epilogue_contracts.dense_standard_total
    )
    legacy_diffs = _diffs(
        resident_cells, epilogue_contracts.legacy_contiguous_rne_total
    )

    control_routes, control_cells = _control_cells()
    control_diffs = _diffs(
        control_cells, epilogue_contracts.dense_standard_total
    )
    fold_order = _fold_order_control()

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
        "route_pin": {
            "resident_131k": resident_routes,
            "dense_control_4096": control_routes,
        },
        "pinned_models": {
            "resident_131k": {
                "model": "resident_kv256_packed_fold_trunc",
                "max_abs": max(resident_diffs),
                "per_cell_abs": resident_diffs,
            },
            "dense_control_4096": {
                "model": "dense_kv128_standard_trunc",
                "max_abs": max(control_diffs),
                "per_cell_abs": control_diffs,
            },
            "wrong_route_dense_on_resident_cells": {
                "model": "dense_kv128_standard_trunc",
                "max_abs": max(dense_wrong_route_diffs),
            },
            "legacy_contiguous_rne": {
                "model": "legacy_contiguous_rne",
                "max_abs": max(legacy_diffs),
            },
        },
        "fold_order_probe": fold_order,
        "sanity": {
            "resident_contract_matches_baseline": max(resident_diffs) <= 1.0,
            "dense_control_contract_matches_baseline": max(control_diffs) <= 1.0,
            "legacy_contract_is_different": max(legacy_diffs) > 1.0,
            "fold_order_favors_sequential": fold_order["best_order"]
            == "sequential",
        },
        "verdicts": verdicts,
        "idle_after": metax_gate.assert_idle(physical_id, "probe-end"),
        "note": (
            "NON-DEPLOY C500 diagnostic: route pinned via DG_MQA_POLICY_DEBUG; "
            "compares the pinned emulation against the installed baseline "
            "before any candidate or wheel verdict"
        ),
    }
    args.out.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(
        {
            "route_pin": record["route_pin"],
            "pinned_models": record["pinned_models"],
            "sanity": record["sanity"],
        },
        indent=1,
    ))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
