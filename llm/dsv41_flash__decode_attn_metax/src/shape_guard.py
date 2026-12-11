#!/usr/bin/env python3
"""Shape-guarded dispatch for the decode-attention candidate (deliverable a).

Rule (binding, coordinator 2026-12-10):
- A candidate is used only on shapes that were individually measured and
  admitted; every other shape runs the deployed baseline.
- A shape is admitted only if the candidate met: util_pct >= 85, OR
  util_pct >= 70 AND operator speedup >= 1.05x vs the deployed kernel, AND no
  unguarded shape regresses (it cannot: the baseline is the default).
- The admitted set is frozen from a measured per-shape table; no unguarded
  shape is ever changed.

Measured C2 (serial-reuse) result: 0/36 shapes admitted — see
`docs/dispatch-table.md`. The mechanism is kept frozen and is reused for the
mcTlass kernel once its per-shape sweep exists.

Integration sketches (deployed source, not applied by this task):

    # deepseek_v4_backend.py, before _maybe_precompute_flashmla_sched_meta:
    from sglang.srt.layers.attention.dsv4 import shape_guard
    kind = "decode" if forward_batch.forward_mode.is_decode() else "verify"
    if shape_guard.should_use(kind, q.shape[0], "sched_meta"):
        _maybe_precompute_flashmla_sched_meta(...)

    # the future mcTlass op:
    if shape_guard.should_use(kind, q.shape[0], "mctlass"):
        o = mctlass_sparse_mla(...)
    else:
        o = flash_mla_with_kvcache(...)   # deployed baseline

Guard values are exact (kind, M) keys; M is the number of query tokens
(bs for decode, 3*bs for draft, 4*bs for verify). No range heuristics.
"""

from typing import Callable, Dict, Optional, Tuple

# Frozen measured-good sets. Empty = deployed baseline everywhere.
ADMITTED_SCHED_META: Tuple[Tuple[str, int], ...] = ()
ADMITTED_MCTLASS: Tuple[Tuple[str, int], ...] = ()

_CANDIDATES: Dict[str, frozenset] = {
    "sched_meta": frozenset(ADMITTED_SCHED_META),
    "mctlass": frozenset(ADMITTED_MCTLASS),
}


def shape_key(kind: str, m_tokens: int) -> Tuple[str, int]:
    if kind not in ("decode", "draft", "verify"):
        raise ValueError(f"unknown forward kind: {kind}")
    if m_tokens <= 0:
        raise ValueError(f"bad token count: {m_tokens}")
    return (kind, int(m_tokens))


def should_use(kind: str, m_tokens: int, candidate: str) -> bool:
    """True only for an explicitly measured-and-admitted serving shape."""
    if candidate not in _CANDIDATES:
        raise ValueError(f"unknown candidate: {candidate}")
    return shape_key(kind, m_tokens) in _CANDIDATES[candidate]


def dispatch(kind: str, m_tokens: int, candidate: str,
             deployed_fn: Callable, candidate_fn: Callable):
    """Call the candidate on an admitted shape, the deployed baseline otherwise."""
    if should_use(kind, m_tokens, candidate):
        return candidate_fn()
    return deployed_fn()


def _self_check(csv_path: str = "docs/dispatch-table.csv") -> None:
    import csv
    try:
        rows = list(csv.DictReader(open(csv_path)))
    except FileNotFoundError:
        print(f"no {csv_path}; admitted sets are {_CANDIDATES}")
        return
    accepted = {(r["shape"].split("_m")[0], int(r["m_tokens"]))
                for r in rows if r.get("meets_acceptance") == "True"}
    assert accepted == set(ADMITTED_SCHED_META), (
        f"measured accepted set {sorted(accepted)} != frozen guard "
        f"{sorted(ADMITTED_SCHED_META)}")
    print(f"guard self-check ok: {len(accepted)}/{len(rows)} shapes admitted "
          f"for sched_meta; mctlass set {sorted(ADMITTED_MCTLASS)}")


if __name__ == "__main__":
    _self_check()
