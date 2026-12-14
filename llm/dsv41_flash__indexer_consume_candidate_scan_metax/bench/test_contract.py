#!/usr/bin/env python3
"""CPU tests for the candidate eligibility, validation, and epilogue contract.

Runs with ``python3 -I bench/test_contract.py`` on a host without numpy or
torch. Imports the stdlib contract from ``solution/`` and cross-checks the
duplicated fp32/TF32 arithmetic against ``bench/correctness.py``.
"""
from __future__ import annotations

import math
import os
import random
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TASK_DIR = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(TASK_DIR, "solution"))

import contract  # noqa: E402
import correctness  # noqa: E402


def _bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", value))[0]


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def test_guard_table() -> None:
    eligible = [
        (32768, 8, 2048, 1),
        (33472, 8, 2048, 1),
        (65536, 8, 2048, 1),
        (131072, 8, 2048, 1),
    ]
    for lc, block_size, n_blocks, requests in eligible:
        _require(
            contract.candidate_eligible(lc, block_size, n_blocks, requests),
            f"expected eligible for {lc}/{block_size}/{n_blocks}/{requests}",
        )
        _require(
            contract.candidate_fallback_reason(
                lc, block_size, n_blocks, requests
            ) is None,
            "eligible case returned a fallback reason",
        )

    fallback = [
        (8192, 8, 1024, 1, "2x narrower"),
        (15360, 8, 1920, 1, "2x narrower"),
        (16384, 8, 2048, 1, "2x narrower"),
        (32767, 8, 2048, 1, "2x narrower"),
        (131072, 8, 2048, 2, "multi-request"),
        (131072, 4, 2048, 1, "block_size"),
        (131072, 8, 0, 1, "empty"),
        (131072, 8, 2049, 1, "exceeds"),
    ]
    for lc, block_size, n_blocks, requests, needle in fallback:
        _require(
            not contract.candidate_eligible(lc, block_size, n_blocks, requests),
            f"expected fallback for {lc}/{block_size}/{n_blocks}/{requests}",
        )
        reason = contract.candidate_fallback_reason(
            lc, block_size, n_blocks, requests
        )
        _require(reason is not None, "fallback case has no reason")
        _require(
            needle in reason,
            f"fallback reason {reason!r} does not mention {needle!r}",
        )


def _valid_kwargs() -> dict:
    return {
        "q_shape": (2, 32, 128),
        "q_dtype": "int8",
        "w_shape": (2, 32),
        "w_dtype": "float32",
        "k_shape": (64, 128),
        "k_dtype": "int8",
        "k_scale_shape": (64,),
        "k_scale_dtype": "float32",
        "blocks_shape": (2, 4),
        "blocks_dtype": "int32",
        "lens_shape": (2,),
        "lens_dtype": "int32",
        "out_shape": (2, 32),
        "out_dtype": "float32",
        "contiguous": True,
        "request_count": 1,
    }


def test_validate_accepts_contracted_inputs() -> None:
    contract.validate_inputs(**_valid_kwargs())


def test_validate_rejections() -> None:
    mutations = [
        ("q_dtype", "bfloat16"),
        ("q_shape", (2, 31, 128)),
        ("k_dtype", "float32"),
        ("blocks_dtype", "int64"),
        ("lens_dtype", "int64"),
        ("w_shape", (3, 32)),
        ("k_scale_shape", (64, 1)),
        ("out_shape", (2, 31)),
        ("out_dtype", "float16"),
        ("contiguous", False),
        ("request_count", 2),
    ]
    for key, value in mutations:
        kwargs = _valid_kwargs()
        kwargs[key] = value
        try:
            contract.validate_inputs(**kwargs)
        except ValueError:
            continue
        raise AssertionError(f"validation accepted mutation {key}={value!r}")


def test_request_length_rejections() -> None:
    contract.validate_request_length(32768, 131072)
    for lc, k_columns in ((131073, 131072), (0, 64), (True, 64), (-1, 64)):
        try:
            contract.validate_request_length(lc, k_columns)
        except ValueError:
            continue
        raise AssertionError(
            f"request length accepted lc={lc!r}, k_columns={k_columns}"
        )


def test_device_rejections() -> None:
    contract.validate_devices("cuda:0", {"w": "cuda:0", "k": "cuda:0"})
    try:
        contract.validate_devices("cuda:0", {"w": "cuda:0", "k": "cuda:1"})
    except ValueError as exc:
        _require("cuda:1" in str(exc), f"unexpected message: {exc}")
    else:
        raise AssertionError("cross-device operands were accepted")
    try:
        contract.validate_devices("", {"w": ""})
    except ValueError:
        pass
    else:
        raise AssertionError("empty q device was accepted")


def test_forced_mixed_batch_raises() -> None:
    kwargs = _valid_kwargs()
    kwargs["request_count"] = 2
    try:
        contract.validate_inputs(**kwargs)
    except ValueError as exc:
        _require("multi-request" in str(exc), f"unexpected message: {exc}")
        return
    raise AssertionError("mixed batch was not rejected")


def test_contract_fma_and_tf32_match_oracle() -> None:
    rnd = random.Random(404)
    for _ in range(300):
        a = correctness.f32(rnd.uniform(-4.0, 4.0))
        b = correctness.f32(rnd.uniform(-4.0, 4.0))
        c = correctness.f32(rnd.uniform(-1.0e5, 1.0e5))
        _require(
            _bits(contract.fma32(a, b, c))
            == _bits(correctness.fma32(a, b, c)),
            "contract and oracle fma32 disagree",
        )
    for bits in (0x3F801000, 0x3F803000, 0xBF801000, 0x7F7FFFFF):
        value = struct.unpack("<f", struct.pack("<I", bits))[0]
        _require(
            _bits(contract.tf32_round(value))
            == _bits(correctness.tf32_round(value)),
            f"contract and oracle tf32_round disagree at 0x{bits:08X}",
        )


def test_epilogue_matches_oracle_epilogue() -> None:
    rnd = random.Random(505)
    for trial in range(5):
        acc = [rnd.randint(-20000, 20000) for _ in range(32)]
        weights = [correctness.f32(rnd.uniform(-1.0, 1.0)) for _ in range(32)]
        k_scale = correctness.f32(rnd.uniform(0.25, 2.0))
        relu = [float(value) if value > 0 else 0.0 for value in acc]
        oracle_total = correctness._weighted_quads(relu, weights, "resident_fold")
        oracle = correctness.f32(oracle_total * correctness.f32(k_scale))
        mirrored = contract.epilogue_cpu(acc, weights, k_scale)
        _require(
            _bits(oracle) == _bits(mirrored),
            f"epilogue mirror differs from the oracle (trial {trial})",
        )


def test_epilogue_wrong_scale_orders_diverge() -> None:
    rnd = random.Random(606)
    for mode in ("pre_relu_scale", "pre_quad_scale"):
        detected = False
        for _ in range(50):
            acc = [rnd.randint(-20000, 20000) for _ in range(32)]
            weights = [correctness.f32(rnd.uniform(-1.0, 1.0)) for _ in range(32)]
            k_scale = correctness.f32(rnd.uniform(0.25, 2.0))
            good = contract.epilogue_cpu(acc, weights, k_scale)
            bad = contract.epilogue_cpu(acc, weights, k_scale, mode=mode)
            if not (math.isnan(good) or math.isnan(bad)) and _bits(good) != _bits(bad):
                detected = True
                break
        _require(detected, f"{mode} was not distinguishable from the contract")


TESTS = [
    test_guard_table,
    test_validate_accepts_contracted_inputs,
    test_validate_rejections,
    test_request_length_rejections,
    test_device_rejections,
    test_forced_mixed_batch_raises,
    test_contract_fma_and_tf32_match_oracle,
    test_epilogue_matches_oracle_epilogue,
    test_epilogue_wrong_scale_orders_diverge,
]


def main() -> int:
    failures = 0
    for test in TESTS:
        try:
            test()
            print(f"PASS {test.__name__}")
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"FAIL {test.__name__}: {type(exc).__name__}: {exc}")
    print(f"{len(TESTS) - failures}/{len(TESTS)} checks passed")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
