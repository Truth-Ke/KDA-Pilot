#!/usr/bin/env python3
"""Host-side performance dispatch on top of the hard candidate guard.

The hard guard (``candidate_eligible``) decides legality; this policy decides
whether the candidate is expected to win. The measured per-chunk parity on
the C500 synthetic aggregate crosses at ``lc ≈ 75k`` (wall), so the production
default keeps requests below 70,000 on the deployed full-width path. The
decision uses only the scalar request length; there is no host sync.

Stdlib-only so the policy and its boundaries can be tested on a CPU host.
"""
from __future__ import annotations

import os

DEFAULT_MIN_LC = 70_000

PATHS = (
    "candidate",
    "fallback_dispatch",
    "fallback_ineligible",
    "fallback_plan",
)


def min_lc_from_env(environ=None) -> int:
    """Read ``KDA_CANDIDATE_MIN_LC``; empty/unset means the default."""
    source = os.environ if environ is None else environ
    raw = source.get("KDA_CANDIDATE_MIN_LC")
    if raw is None or raw == "":
        return DEFAULT_MIN_LC
    return int(raw)


def dispatch_decision(
    lc_max: int,
    *,
    min_lc: int = DEFAULT_MIN_LC,
    hard_eligible: bool,
    plan_fallback: bool = False,
) -> dict:
    """Return the chosen path and its inputs.

    ``candidate`` requires the hard guard, ``lc_max >= min_lc``, and no plan
    fallback. ``fallback_dispatch`` is a performance choice on a legal
    request; ``fallback_ineligible`` fails the hard guard; ``fallback_plan``
    is a caller-supplied exclusion (used by an aggregate plan).
    """
    if not isinstance(lc_max, int) or isinstance(lc_max, bool) or lc_max < 0:
        raise ValueError(f"lc_max must be a non-negative int, got {lc_max!r}")
    if not isinstance(min_lc, int) or isinstance(min_lc, bool) or min_lc < 0:
        raise ValueError(f"min_lc must be a non-negative int, got {min_lc!r}")
    if not isinstance(hard_eligible, bool):
        raise ValueError("hard_eligible must be a bool")
    if not isinstance(plan_fallback, bool):
        raise ValueError("plan_fallback must be a bool")
    dispatch_eligible = hard_eligible and lc_max >= min_lc
    if not hard_eligible:
        path = "fallback_ineligible"
    elif not dispatch_eligible:
        path = "fallback_dispatch"
    elif plan_fallback:
        path = "fallback_plan"
    else:
        path = "candidate"
    return {
        "lc_max": lc_max,
        "min_lc": min_lc,
        "hard_eligible": hard_eligible,
        "dispatch_eligible": dispatch_eligible,
        "plan_fallback": plan_fallback,
        "path": path,
        "candidate": path == "candidate",
    }
