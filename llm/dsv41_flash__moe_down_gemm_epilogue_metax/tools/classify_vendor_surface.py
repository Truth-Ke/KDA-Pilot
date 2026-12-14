#!/usr/bin/env python3
"""Classify a recorded mctlassEx surface record for the C550 combine question.

The input is a JSON record collected by read-only commands from a wheel. The
tool never imports a vendor module, uses the network, or modifies a binary.
It returns PASS/FAIL/UNKNOWN for six axes and a fail-closed overall verdict.

Axes:
1. API/header presence
2. arch instantiation
3. per-channel scale support
4. routing contract
5. Python reachability
6. ABI/version

Overall verdicts:
- NO_GO: stale wheel hash or an explicit hard reject;
- INSUFFICIENT_EVIDENCE: any required section/field is missing or ambiguous;
- SURFACE_INCOMPLETE: every axis was evaluated and at least one failed;
- GO_PENDING_REPRO: every axis passed, but the tool never auto-promotes; a
  standalone repro and human review are still required.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

PASS = "PASS"
FAIL = "FAIL"
UNKNOWN = "UNKNOWN"


def _get(record: dict, section: str, key: str, default=None):
    value = record.get(section)
    if not isinstance(value, dict):
        return default
    return value.get(key, default)


def _axis_api(record: dict) -> tuple[str, list[str], list[str]]:
    section = record.get("api")
    if not isinstance(section, dict):
        return UNKNOWN, [], ["api"]
    required = ["header_present", "python_wrapper_present", "combine_symbol"]
    missing = [key for key in required if key not in section]
    if missing:
        return UNKNOWN, [], [f"api.{key}" for key in missing]
    reasons = []
    if not section.get("header_present"):
        reasons.append("the C header is absent")
    if not section.get("python_wrapper_present"):
        reasons.append("the Python wrapper is absent")
    if not section.get("combine_symbol"):
        reasons.append("no combine symbol is exported")
    if reasons:
        return FAIL, reasons, []
    return PASS, [], []


def _axis_arch(record: dict) -> tuple[str, list[str], list[str]]:
    section = record.get("arch")
    if not isinstance(section, dict):
        return UNKNOWN, [], ["arch"]
    missing = [key for key in ("instantiated_arches", "xcore1000_combine_kernel", "xcore1000_kernels") if key not in section]
    if missing:
        return UNKNOWN, [], [f"arch.{key}" for key in missing]
    arches = section.get("instantiated_arches") or []
    kernels = section.get("xcore1000_kernels") or []
    reasons = []
    if not section.get("xcore1000_combine_kernel"):
        reasons.append("no xcore1000/C550 combine kernel is instantiated")
    if not any("combine" in str(kernel).lower() for kernel in kernels):
        reasons.append("the xcore1000 kernel inventory has no *_combine_* kernel")
    non_c600 = [arch for arch in arches if str(arch).lower() not in {"arch3", "c600u"}]
    if not non_c600 and arches:
        reasons.append(f"only arch3/C600U combine kernels are present: {arches}")
    if reasons:
        return FAIL, reasons, []
    return PASS, [], []


def _axis_scale(record: dict) -> tuple[str, list[str], list[str]]:
    section = record.get("scale")
    if not isinstance(section, dict):
        return UNKNOWN, [], ["scale"]
    missing = [key for key in ("per_channel_supported", "is_blockwise") if key not in section]
    if missing:
        return UNKNOWN, [], [f"scale.{key}" for key in missing]
    reasons = []
    if not section.get("per_channel_supported"):
        reasons.append("per-channel int8xint4 is not supported")
    if section.get("is_blockwise"):
        reasons.append("the wrapper is gated on is_blockwise=True (blockwise FP4/FP8)")
    if reasons:
        return FAIL, reasons, []
    return PASS, [], []


def _axis_routing(record: dict) -> tuple[str, list[str], list[str]]:
    section = record.get("routing")
    if not isinstance(section, dict):
        return UNKNOWN, [], ["routing"]
    missing = [key for key in ("standard_token_ids", "ep_packed_recv") if key not in section]
    if missing:
        return UNKNOWN, [], [f"routing.{key}" for key in missing]
    reasons = []
    if not section.get("standard_token_ids"):
        reasons.append("the surface does not accept the deployed token_ids/expert_ids routing")
    if section.get("ep_packed_recv") and not section.get("standard_token_ids"):
        reasons.append("the surface requires EP-style packed_recv_* routing")
    if reasons:
        return FAIL, reasons, []
    return PASS, [], []


def _axis_reachability(record: dict) -> tuple[str, list[str], list[str]]:
    section = record.get("reachability")
    if not isinstance(section, dict) or "sglang_references" not in section:
        return UNKNOWN, [], ["reachability.sglang_references"]
    references = section.get("sglang_references")
    if not isinstance(references, int):
        return UNKNOWN, [], ["reachability.sglang_references"]
    if references <= 0:
        return FAIL, ["deployed SGLang has zero references to the surface"], []
    return PASS, [], []


def _axis_abi(record: dict) -> tuple[str, list[str], list[str]]:
    section = record.get("abi")
    if not isinstance(section, dict):
        return UNKNOWN, [], ["abi"]
    missing = [key for key in ("dist_info", "header_line_count", "pybind_exports") if key not in section]
    if missing:
        return UNKNOWN, [], [f"abi.{key}" for key in missing]
    reasons = []
    if not section.get("dist_info"):
        reasons.append("the wheel dist-info is missing")
    if not section.get("header_line_count"):
        reasons.append("the header line count is missing")
    if not section.get("pybind_exports"):
        reasons.append("the pybind export list is empty")
    if reasons:
        return FAIL, reasons, []
    return PASS, [], []


AXES = {
    "api_header": _axis_api,
    "arch_instantiation": _axis_arch,
    "per_channel_scale": _axis_scale,
    "routing_contract": _axis_routing,
    "python_reachability": _axis_reachability,
    "abi_version": _axis_abi,
}


def classify(record: dict) -> dict:
    wheels = record.get("wheel") if isinstance(record.get("wheel"), dict) else {}
    actual_wheel = wheels.get("libmctlassEx_sha256")
    expected_wheel = wheels.get("expected_wheel_sha256")
    hard_reject = bool(record.get("hard_reject", False))

    axes: dict[str, str] = {}
    reasons: list[str] = []
    missing: list[str] = []
    for name, function in AXES.items():
        status, axis_reasons, axis_missing = function(record)
        axes[name] = status
        reasons.extend(f"{name}: {reason}" for reason in axis_reasons)
        missing.extend(f"{name}: {item}" for item in axis_missing)

    repro = record.get("repro") if isinstance(record.get("repro"), dict) else {}
    repro_present = bool(repro.get("standalone_repro_path"))

    if hard_reject or (actual_wheel and expected_wheel and actual_wheel != expected_wheel):
        overall = "NO_GO"
        reasons.insert(0, "the wheel hash is stale or the record is hard-rejected")
    elif any(status == UNKNOWN for status in axes.values()) or not actual_wheel or not expected_wheel:
        overall = "INSUFFICIENT_EVIDENCE"
    elif any(status == FAIL for status in axes.values()):
        overall = "SURFACE_INCOMPLETE"
    else:
        overall = "GO_PENDING_REPRO"
        if not repro_present:
            missing.append("repro.standalone_repro_path")

    return {
        "fixture_id": record.get("id", "unnamed"),
        "axes": axes,
        "overall": overall,
        "reasons": reasons,
        "missing_evidence": missing,
        "repro_present": repro_present,
        "human_review_required": True,
        "vendor_imported": False,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", required=True, type=Path)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)

    record = json.loads(args.fixture.read_text(encoding="utf-8"))
    result = classify(record)
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(text, encoding="utf-8")
    sys.stdout.write(text)
    return 0 if result["overall"] != "NO_GO" else 2


if __name__ == "__main__":
    sys.exit(main())
