#!/usr/bin/env python3
"""Classify a recorded mctlassEx surface record for the C550 combine question.

The input is a JSON record collected by read-only commands from a wheel. The
tool never imports a vendor module, uses the network, or modifies a binary.
It returns PASS/FAIL/UNKNOWN for six axes and a fail-closed overall verdict.

The record is untrusted: booleans must be JSON booleans, counts must be
integers, hashes must be 64-hex strings, and kernel/export collections must be
non-empty string lists. A missing, null, wrong-typed, or empty required value
is UNKNOWN, never PASS. The wheel hash is pinned independently with
`--expected-wheel-sha256`; the record's own `expected_wheel_sha256` is
advisory and is not used as a pin.

Overall verdicts:
- NO_GO: the recorded wheel hash does not match the independent pin;
- INSUFFICIENT_EVIDENCE: a required value is missing, null, wrong-typed, or a
  missing/ambiguous axis exists, or the wheel pin is absent;
- SURFACE_INCOMPLETE: every axis was evaluated and at least one failed;
- GO_PENDING_REPRO: every axis passed, but the tool never auto-promotes; a
  standalone repro and human review are still required.

Exit status is 0 only for GO_PENDING_REPRO and 2 for every other verdict.
Automation should parse `overall`, not just the exit status.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

PASS = "PASS"
FAIL = "FAIL"
UNKNOWN = "UNKNOWN"
HEX64 = re.compile(r"^[0-9a-f]{64}$")
HEX_COMMIT = re.compile(r"^[0-9a-f]{7,40}$")
KERNEL_NAME = re.compile(r"^Mck_.*combine.*$", re.IGNORECASE)
FORBIDDEN_KERNEL_FRAGMENTS = ("mctlassex", "gemmmaskedgroupedcombine", "no_combine")


def is_bool(value) -> bool:
    return isinstance(value, bool)


def is_count(value, minimum: int = 0) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= minimum


def is_hex64(value) -> bool:
    return isinstance(value, str) and bool(HEX64.match(value))


def is_string(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def is_string_list(value, nonempty: bool = True) -> bool:
    if not isinstance(value, list) or not all(is_string(item) for item in value):
        return False
    return bool(value) if nonempty else True


def get_section(record: dict, name: str) -> dict | None:
    section = record.get(name)
    return section if isinstance(section, dict) else None


def missing(row: dict, path: str) -> None:
    row["missing"].append(path)


def require_bool(row: dict, section: dict, key: str, path: str) -> bool | None:
    value = section.get(key)
    if not is_bool(value):
        missing(row, path)
        return None
    return value


def require_count(row: dict, section: dict, key: str, path: str, minimum: int = 0) -> int | None:
    value = section.get(key)
    if not is_count(value, minimum):
        missing(row, path)
        return None
    return value


def require_hex(row: dict, section: dict, key: str, path: str) -> str | None:
    value = section.get(key)
    if not is_hex64(value):
        missing(row, path)
        return None
    return value


def require_string(row: dict, section: dict, key: str, path: str) -> str | None:
    value = section.get(key)
    if not is_string(value):
        missing(row, path)
        return None
    return value


def require_string_list(row: dict, section: dict, key: str, path: str) -> list[str] | None:
    value = section.get(key)
    if not is_string_list(value):
        missing(row, path)
        return None
    return value


def axis_api(record: dict, pins: dict) -> dict:
    row = {"status": UNKNOWN, "reasons": [], "missing": []}
    section = get_section(record, "api")
    if section is None:
        missing(row, "api")
        return row
    header = require_bool(row, section, "header_present", "api.header_present")
    wrapper = require_bool(row, section, "python_wrapper_present", "api.python_wrapper_present")
    symbol = require_bool(row, section, "combine_symbol", "api.combine_symbol")
    source = require_string(row, section, "combine_symbol_source", "api.combine_symbol_source")
    exports = require_string_list(row, section, "pybind_exports", "api.pybind_exports")
    header_hash = require_hex(row, section, "header_sha256", "api.header_sha256")
    wrapper_hash = require_hex(row, section, "wrapper_sha256", "api.wrapper_sha256")
    if row["missing"]:
        return row
    if source not in {"nm", "pybind"}:
        missing(row, "api.combine_symbol_source must be nm or pybind")
        return row
    if not any("combine" in export.lower() and "no_combine" not in export.lower() for export in exports):
        row["reasons"].append("no pybind export exposes a combine entry point")
    if pins.get("header_sha256") and header_hash != pins["header_sha256"]:
        row["reasons"].append("the header SHA-256 does not match the independent pin")
    if pins.get("wrapper_sha256") and wrapper_hash != pins["wrapper_sha256"]:
        row["reasons"].append("the wrapper SHA-256 does not match the independent pin")
    if not header:
        row["reasons"].append("the C header is absent")
    if not wrapper:
        row["reasons"].append("the Python wrapper is absent")
    if not symbol:
        row["reasons"].append("no combine symbol is exported")
    row["status"] = FAIL if row["reasons"] else PASS
    return row


def axis_arch(record: dict, pins: dict) -> dict:
    row = {"status": UNKNOWN, "reasons": [], "missing": []}
    section = get_section(record, "arch")
    if section is None:
        missing(row, "arch")
        return row
    arches = require_string_list(row, section, "instantiated_arches", "arch.instantiated_arches")
    flag = require_bool(row, section, "xcore1000_combine_kernel", "arch.xcore1000_combine_kernel")
    kernels = require_string_list(row, section, "xcore1000_kernels", "arch.xcore1000_kernels")
    fatbin_hash = require_hex(row, section, "fatbin_sha256", "arch.fatbin_sha256")
    fatbin_source = require_string(row, section, "fatbin_source", "arch.fatbin_source")
    evidence_source = require_string(row, section, "evidence_source", "arch.evidence_source")
    if row["missing"]:
        return row
    if pins.get("fatbin_sha256") and fatbin_hash != pins["fatbin_sha256"]:
        row["reasons"].append("the xcore1000 fatbin SHA-256 does not match the independent pin")
    known = {"xcore1000", "c550", "arch3", "c600u"}
    unknown_arches = [arch for arch in arches if arch.lower() not in known]
    if unknown_arches:
        missing(row, f"arch.instantiated_arches contains unknown tokens: {unknown_arches}")
        return row
    if not any(arch.lower() in {"xcore1000", "c550"} for arch in arches):
        if arches and all(arch.lower() in {"arch3", "c600u"} for arch in arches):
            row["reasons"].append(f"only arch3/C600U combine kernels are present: {arches}")
        else:
            missing(row, "arch.instantiated_arches has no xcore1000/c550 entry")
            return row
    strict_kernels = [
        kernel
        for kernel in kernels
        if KERNEL_NAME.match(kernel)
        and not any(fragment in kernel.lower() for fragment in FORBIDDEN_KERNEL_FRAGMENTS)
    ]
    if not flag:
        row["reasons"].append("no xcore1000/C550 combine kernel is instantiated")
    if not strict_kernels:
        row["reasons"].append("the xcore1000 kernel inventory has no strict Mck_*_combine_* kernel")
    if flag and not strict_kernels:
        row["reasons"].append("xcore1000_combine_kernel is true but no strict combine kernel is listed")
    row["status"] = FAIL if row["reasons"] else PASS
    return row


def axis_scale(record: dict, pins: dict) -> dict:
    row = {"status": UNKNOWN, "reasons": [], "missing": []}
    section = get_section(record, "scale")
    if section is None:
        missing(row, "scale")
        return row
    per_channel = require_bool(row, section, "per_channel_supported", "scale.per_channel_supported")
    blockwise = require_bool(row, section, "is_blockwise", "scale.is_blockwise")
    a_dtype = require_string(row, section, "a_dtype", "scale.a_dtype")
    b_dtype = require_string(row, section, "b_dtype", "scale.b_dtype")
    group_size = section.get("group_size", "MISSING")
    if group_size != "MISSING" and group_size is not None and not is_count(group_size):
        missing(row, "scale.group_size must be null (per-channel) or an integer")
    a_layout = require_string(row, section, "a_scale_layout", "scale.a_scale_layout")
    b_layout = require_string(row, section, "b_scale_layout", "scale.b_scale_layout")
    if row["missing"]:
        return row
    if group_size != "MISSING" and group_size is not None:
        row["reasons"].append("group_size is not null; the deployed model is per-channel")
    if a_dtype != "int8":
        row["reasons"].append(f"A dtype is {a_dtype}, not int8")
    if b_dtype != "int4":
        row["reasons"].append(f"B dtype is {b_dtype}, not int4")
    if "per_token" not in a_layout.lower() and "1d" not in a_layout.lower():
        row["reasons"].append("A scale is not per-token/1-D")
    if "per_channel" not in b_layout.lower():
        row["reasons"].append("B scale is not per-channel")
    if not per_channel:
        row["reasons"].append("per-channel int8xint4 is not supported")
    if blockwise:
        row["reasons"].append("the wrapper is gated on is_blockwise=True (blockwise FP4/FP8)")
    row["status"] = FAIL if row["reasons"] else PASS
    return row


def axis_routing(record: dict, pins: dict) -> dict:
    row = {"status": UNKNOWN, "reasons": [], "missing": []}
    section = get_section(record, "routing")
    if section is None:
        missing(row, "routing")
        return row
    standard = require_bool(row, section, "standard_token_ids", "routing.standard_token_ids")
    ep = require_bool(row, section, "ep_packed_recv", "routing.ep_packed_recv")
    topk = require_count(row, section, "topk", "routing.topk", 1)
    sorted_ids = require_bool(row, section, "sorted_token_ids", "routing.sorted_token_ids")
    expert_ids = require_bool(row, section, "expert_ids", "routing.expert_ids")
    padded = require_bool(row, section, "num_tokens_post_padded", "routing.num_tokens_post_padded")
    sentinel = section.get("sentinel_token_id")
    if not (isinstance(sentinel, int) and not isinstance(sentinel, bool) and sentinel == -1):
        missing(row, "routing.sentinel_token_id must be -1")
    if row["missing"]:
        return row
    if standard and ep:
        missing(row, "routing.standard_token_ids and routing.ep_packed_recv are contradictory")
        return row
    if topk != 6:
        row["reasons"].append(f"topk is {topk}, not 6")
    if not sorted_ids or not expert_ids or not padded:
        row["reasons"].append("the standard sorted_token_ids/expert_ids/num_tokens_post_padded routing is incomplete")
    if not standard:
        row["reasons"].append("the surface does not accept the deployed token_ids/expert_ids routing")
    if ep and not standard:
        row["reasons"].append("the surface requires EP-style packed_recv_* routing")
    row["status"] = FAIL if row["reasons"] else PASS
    return row


def axis_reachability(record: dict, pins: dict) -> dict:
    row = {"status": UNKNOWN, "reasons": [], "missing": []}
    section = get_section(record, "reachability")
    if section is None:
        missing(row, "reachability")
        return row
    references = require_count(row, section, "sglang_references", "reachability.sglang_references", 0)
    commit = section.get("sglang_tree_commit")
    if not (isinstance(commit, str) and HEX_COMMIT.match(commit)):
        missing(row, "reachability.sglang_tree_commit must be a 7-40 hex commit")
    call_path = require_string(row, section, "call_path", "reachability.call_path")
    if row["missing"]:
        return row
    if references <= 0:
        row["reasons"].append("deployed SGLang has zero references to the surface")
    elif not call_path:
        missing(row, "reachability.call_path is required for a positive reference count")
    row["status"] = FAIL if row["reasons"] else PASS
    return row


def axis_abi(record: dict, pins: dict) -> dict:
    row = {"status": UNKNOWN, "reasons": [], "missing": []}
    section = get_section(record, "abi")
    if section is None:
        missing(row, "abi")
        return row
    dist_info = require_string(row, section, "dist_info", "abi.dist_info")
    line_count = require_count(row, section, "header_line_count", "abi.header_line_count", 1)
    exports = require_string_list(row, section, "pybind_exports", "abi.pybind_exports")
    header_hash = require_hex(row, section, "header_sha256", "abi.header_sha256")
    wrapper_hash = require_hex(row, section, "wrapper_sha256", "abi.wrapper_sha256")
    if row["missing"]:
        return row
    if pins.get("header_sha256") and header_hash != pins["header_sha256"]:
        row["reasons"].append("the ABI header SHA-256 does not match the independent pin")
    if pins.get("wrapper_sha256") and wrapper_hash != pins["wrapper_sha256"]:
        row["reasons"].append("the ABI wrapper SHA-256 does not match the independent pin")
    if not any("combine" in export.lower() for export in exports):
        row["reasons"].append("the pybind export list has no combine entry point")
    row["status"] = FAIL if row["reasons"] else PASS
    return row


AXES = {
    "api_header": axis_api,
    "arch_instantiation": axis_arch,
    "per_channel_scale": axis_scale,
    "routing_contract": axis_routing,
    "python_reachability": axis_reachability,
    "abi_version": axis_abi,
}


def classify(record: dict, pins: dict) -> dict:
    wheels = get_section(record, "wheel") or {}
    actual_wheel = wheels.get("libmctlassEx_sha256")
    wheel_version = wheels.get("version")
    expected = pins.get("wheel_sha256")
    missing_pin = not is_hex64(expected)

    axes: dict[str, str] = {}
    reasons: list[str] = []
    missing_evidence: list[str] = []
    for name, function in AXES.items():
        axis = function(record, pins)
        axes[name] = axis["status"]
        reasons.extend(f"{name}: {reason}" for reason in axis["reasons"])
        missing_evidence.extend(f"{name}: {item}" for item in axis["missing"])

    repro = record.get("repro") if isinstance(record.get("repro"), dict) else {}
    repro_present = bool(repro.get("standalone_repro_path"))

    if missing_pin:
        overall = "INSUFFICIENT_EVIDENCE"
        missing_evidence.append("wheel_pin: --expected-wheel-sha256 is required and must be 64-hex")
    elif not is_hex64(actual_wheel):
        overall = "INSUFFICIENT_EVIDENCE"
        missing_evidence.append("wheel.libmctlassEx_sha256 must be a 64-hex string")
    elif actual_wheel != expected:
        overall = "NO_GO"
        reasons.insert(0, "the recorded wheel hash does not match the independent pin")
    elif not is_string(wheel_version):
        overall = "INSUFFICIENT_EVIDENCE"
        missing_evidence.append("wheel.version")
    elif any(status == UNKNOWN for status in axes.values()):
        overall = "INSUFFICIENT_EVIDENCE"
    elif any(status == FAIL for status in axes.values()):
        overall = "SURFACE_INCOMPLETE"
    else:
        overall = "GO_PENDING_REPRO"
        if not repro_present:
            missing_evidence.append("repro.standalone_repro_path")

    return {
        "fixture_id": record.get("id", "unnamed"),
        "axes": axes,
        "overall": overall,
        "reasons": reasons,
        "missing_evidence": missing_evidence,
        "repro_present": repro_present,
        "wheel_pin": expected if is_hex64(expected) else None,
        "human_review_required": True,
        "vendor_imported": False,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", required=True, type=Path)
    parser.add_argument("--expected-wheel-sha256", required=False, default=None)
    parser.add_argument("--expected-header-sha256", default=None)
    parser.add_argument("--expected-wrapper-sha256", default=None)
    parser.add_argument("--expected-fatbin-sha256", default=None)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)

    record = json.loads(args.fixture.read_text(encoding="utf-8"))
    pins = {
        "wheel_sha256": args.expected_wheel_sha256,
        "header_sha256": args.expected_header_sha256,
        "wrapper_sha256": args.expected_wrapper_sha256,
        "fatbin_sha256": args.expected_fatbin_sha256,
    }
    result = classify(record, pins)
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(text, encoding="utf-8")
    sys.stdout.write(text)
    return 0 if result["overall"] == "GO_PENDING_REPRO" else 2


if __name__ == "__main__":
    sys.exit(main())
