#!/usr/bin/env python3
"""CPU tests for the host-side lc-threshold dispatch policy."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from dispatch_policy import (  # noqa: E402
    DEFAULT_MIN_LC,
    dispatch_decision,
    min_lc_from_env,
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def test_default_is_70k() -> None:
    _require(DEFAULT_MIN_LC == 70_000, f"default {DEFAULT_MIN_LC}")


def test_parity_boundaries() -> None:
    low = dispatch_decision(66_944, hard_eligible=True)
    _require(low["path"] == "fallback_dispatch", f"66,944 -> {low['path']}")
    _require(low["candidate"] is False, "66,944 selected the candidate")
    high = dispatch_decision(75_312, hard_eligible=True)
    _require(high["path"] == "candidate", f"75,312 -> {high['path']}")
    _require(high["candidate"] is True, "75,312 did not select the candidate")
    edge = dispatch_decision(70_000, hard_eligible=True)
    _require(edge["path"] == "candidate", f"70,000 -> {edge['path']}")


def test_hard_guard_is_separate() -> None:
    result = dispatch_decision(131_072, hard_eligible=False)
    _require(result["path"] == "fallback_ineligible", result["path"])
    _require(result["dispatch_eligible"] is False, "hard-ineligible dispatch flag")


def test_plan_fallback_wins() -> None:
    result = dispatch_decision(
        131_072, hard_eligible=True, plan_fallback=True
    )
    _require(result["path"] == "fallback_plan", result["path"])
    _require(result["candidate"] is False, "plan fallback selected the candidate")
    low = dispatch_decision(
        50_208, hard_eligible=True, plan_fallback=True
    )
    _require(low["path"] == "fallback_dispatch", low["path"])


def test_min_lc_zero_restores_contract_gate() -> None:
    result = dispatch_decision(32_768, min_lc=0, hard_eligible=True)
    _require(result["path"] == "candidate", result["path"])


def test_min_lc_env() -> None:
    _require(min_lc_from_env({}) == DEFAULT_MIN_LC, "unset env")
    _require(min_lc_from_env({"KDA_CANDIDATE_MIN_LC": ""}) == DEFAULT_MIN_LC, "empty env")
    _require(
        min_lc_from_env({"KDA_CANDIDATE_MIN_LC": "50000"}) == 50_000,
        "explicit env",
    )
    try:
        min_lc_from_env({"KDA_CANDIDATE_MIN_LC": "not-a-number"})
    except ValueError:
        pass
    else:
        raise AssertionError("invalid env accepted")


def test_preflight_dispatch_table() -> None:
    """The committed dry-run table applies the 70k policy, not just the guard."""
    with tempfile.TemporaryDirectory() as temp_dir:
        out = Path(temp_dir) / "results.jsonl"
        env = dict(os.environ)
        env["KDA_CANDIDATE_MIN_LC"] = "70000"
        completed = subprocess.run(
            [
                sys.executable,
                "-I",
                str(HERE / "benchmark.py"),
                "--dry-run",
                "--out",
                str(out),
            ],
            check=False,
            capture_output=True,
            text=True,
            env=env,
        )
        _require(completed.returncode == 0, completed.stderr[-500:])
        records = [
            json.loads(line)
            for line in out.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    _require(len(records) == 1, f"{len(records)} dry-run records")
    table = records[0]["dispatch_table"]
    by_id = {row["id"]: row for row in table}
    _require(
        by_id["chunk_first_elig_ramp_m1024"]["path"] == "fallback_dispatch",
        by_id["chunk_first_elig_ramp_m1024"]["path"],
    )
    _require(
        by_id["boundary_lc32768_m4096"]["path"] == "fallback_dispatch",
        by_id["boundary_lc32768_m4096"]["path"],
    )
    _require(
        by_id["tail_lc131k_m1024_b512m"]["path"] == "candidate",
        by_id["tail_lc131k_m1024_b512m"]["path"],
    )
    _require(
        by_id["edge_partial_newest_block"]["path"] == "candidate",
        by_id["edge_partial_newest_block"]["path"],
    )
    for row in table:
        _require(row["min_lc"] == 70_000, row)
        _require(row["candidate"] is (row["path"] == "candidate"), row)
        _require(row["fallback"] is (not row["candidate"]), row)
        _require(
            row["path"]
            in {"candidate", "fallback_dispatch", "fallback_ineligible", "fallback_plan"},
            row,
        )


def test_rejections() -> None:
    for kwargs in (
        {"lc_max": -1, "hard_eligible": True},
        {"lc_max": 131_072, "hard_eligible": 1},
        {"lc_max": 131_072, "hard_eligible": True, "min_lc": -1},
        {"lc_max": 131_072, "hard_eligible": True, "plan_fallback": "yes"},
    ):
        try:
            dispatch_decision(**kwargs)
        except ValueError:
            continue
        raise AssertionError(f"accepted {kwargs!r}")


TESTS = [
    test_default_is_70k,
    test_parity_boundaries,
    test_hard_guard_is_separate,
    test_plan_fallback_wins,
    test_min_lc_zero_restores_contract_gate,
    test_min_lc_env,
    test_preflight_dispatch_table,
    test_rejections,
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
    print(f"{len(TESTS) - failures}/{len(TESTS)} dispatch checks passed")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
