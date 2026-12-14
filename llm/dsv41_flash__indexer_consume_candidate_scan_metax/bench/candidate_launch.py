#!/usr/bin/env python3
"""Pure-Python factories for the candidate launch closures.

The benchmark needs two distinct candidate closures for a fallback row:

* the **correctness** closure runs the deployed call and then gathers the
  candidate columns so ``compare_outputs`` can check bit identity;
* the **timed** closure runs only the deployed call, matching the production
  fallback where the candidate kernel is not dispatched and no candidate-width
  array is materialized.

Keeping the factories stdlib-only lets the CPU suite execute a runtime spy
test without importing torch.
"""
from __future__ import annotations


def _check_callable(name: str, value) -> None:
    if not callable(value):
        raise TypeError(f"{name} must be callable, got {type(value).__name__}")


def make_correctness_launch(deployed, gather, on_call=None):
    """Return a closure that runs deployed + gather (correctness only)."""
    _check_callable("deployed", deployed)
    _check_callable("gather", gather)
    if on_call is not None:
        _check_callable("on_call", on_call)

    def launch() -> None:
        if on_call is not None:
            on_call()
        deployed()
        gather()

    return launch


def make_timed_launch(deployed, on_call=None):
    """Return a closure that runs only the deployed call (production fallback)."""
    _check_callable("deployed", deployed)
    if on_call is not None:
        _check_callable("on_call", on_call)

    def launch() -> None:
        if on_call is not None:
            on_call()
        deployed()

    return launch
