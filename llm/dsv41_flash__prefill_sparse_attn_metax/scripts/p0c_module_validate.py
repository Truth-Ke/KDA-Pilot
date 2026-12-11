"""Validate the P0c `publish_tile_blocks_aot` module integration on GPU7.

Run only after the service window closes and mx-smi shows GPU7 free:

  CUDA_VISIBLE_DEVICES=7 taskset -c 192-207 \
    PYTHONPATH=/path/to/patched-tree/python \
    python scripts/p0c_module_validate.py \
      --tree /path/to/patched-tree --case both \
      --out runs/run_00X/p0c_module_validate.json

Checks:
  - env OFF: module returns False, counters do not move, blocks untouched
    (the caller falls through to the deployed torch loop);
  - env ON: module returns True, `fast` +1, `fallback`/`guard_fail` +0, and
    the output is bitwise equal to the raw `fast_topk_path` (same AOT op);
  - env ON guard: block_size=16 and budget>2048 return False with
    `guard_fail`/`fallback` +1 (per-shape fallback, not an exception).
No service access. GPU7 only; this is an operator/module test, not e2e.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from contextlib import contextmanager

# The tree's `python/` must win before importing sglang.
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_REPO, "scripts"))

import torch  # noqa: E402

ENV = "SGLANG_OPT_DSV4_PUBLISH_FAST_TOPK"
MODULE = "sglang.srt.layers.attention.dsv4.v41_indexer.publish_fast_topk"


@contextmanager
def flag(value: bool):
    """Set the env gate; also use the EnvBool override when available."""
    os.environ[ENV] = "1" if value else "0"
    try:
        from sglang.srt.environ import envs

        field = getattr(envs, "SGLANG_OPT_DSV4_PUBLISH_FAST_TOPK")
        with field.override(value):
            yield
        return
    except (AttributeError, TypeError):
        pass
    yield


def delta(before: dict, after: dict) -> dict:
    keys = set(before) | set(after)
    return {k: int(after.get(k, 0)) - int(before.get(k, 0)) for k in keys}


def compare_rows(ref, out, keys):
    """Bitwise/set/tie comparison; returns (bad_rows, tie_rows)."""
    from p0c_publish_fast_topk_ab import set_equal_row, value_multiset_equal

    bad = tie = 0
    for i in range(out.shape[0]):
        a, b = ref[i], out[i]
        if bool(torch.equal(a, b)):
            continue
        if set_equal_row(a, b) or value_multiset_equal(keys[i], a, b):
            tie += 1
            continue
        bad += 1
    return bad, tie


def case(mod, build, fast_topk_path, amax8_varlen, name, req_rows, width):
    logits, lens, nblk, slices, total, budget = build(req_rows, width)
    rows = logits.shape[0]
    ref = fast_topk_path(logits, lens, budget)
    nkeys = -(-width // 8)
    keys = logits.new_empty(rows, -(-nkeys // 4) * 4)
    amax8_varlen(logits, lens, out=keys)

    # env OFF: must not touch the buffer or counters.
    blocks_off = torch.full((rows, budget), -1, dtype=torch.int32,
                            device=logits.device)
    before = mod.stats()
    with flag(False):
        ok_off = mod.publish_tile_blocks_aot(logits, lens, blocks_off,
                                             block_size=8)
    after_off = mod.stats()
    d_off = delta(before, after_off)
    off_untouched = bool(torch.all(blocks_off == -1))
    if ok_off or not off_untouched or any(d_off.values()):
        raise SystemExit(
            f"{name}: env OFF failed ok={ok_off} untouched={off_untouched} "
            f"delta={d_off}")

    # env ON: AOT path runs, counters move, output equals the raw op.
    blocks_on = torch.full((rows, budget), -1, dtype=torch.int32,
                           device=logits.device)
    before = mod.stats()
    with flag(True):
        ok_on = mod.publish_tile_blocks_aot(logits, lens, blocks_on,
                                            block_size=8)
    after_on = mod.stats()
    d_on = delta(before, after_on)
    if not ok_on or d_on.get("fast") != 1 or d_on.get("fallback") != 0 \
            or d_on.get("guard_fail") != 0:
        raise SystemExit(f"{name}: env ON failed ok={ok_on} delta={d_on}")
    if not bool(torch.equal(blocks_on, ref)):
        bad, tie = compare_rows(ref, blocks_on, keys)
        if bad:
            raise SystemExit(f"{name}: {bad} bad rows vs fast_topk ({tie} tie)")
        tie_rows = tie
    else:
        tie_rows = 0

    # Guard: wrong block size and budget>2048 must fall back, not throw.
    guard = {}
    for gname, kwargs, gblocks in (
        ("block_size_16", {"block_size": 16},
         torch.full((rows, budget), -1, dtype=torch.int32,
                    device=logits.device)),
        ("budget_2049", {"block_size": 8},
         torch.full((rows, 2049), -1, dtype=torch.int32,
                    device=logits.device)),
    ):
        before = mod.stats()
        with flag(True):
            ok = mod.publish_tile_blocks_aot(logits, lens, gblocks, **kwargs)
        d = delta(before, mod.stats())
        guard[gname] = {"ok": ok, "delta": d}
        if ok or d.get("fallback") != 1 or d.get("guard_fail") != 1:
            raise SystemExit(f"{name}: guard {gname} failed ok={ok} delta={d}")

    return {
        "rows": rows,
        "width": width,
        "budget": budget,
        "env_off": {"ok": ok_off, "untouched": off_untouched,
                    "delta": d_off},
        "env_on": {"ok": ok_on, "delta": d_on, "tie_rows": tie_rows},
        "guard": guard,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True,
                    help="patched workspace root containing python/sglang")
    ap.add_argument("--case", choices=["short", "long", "both"], default="both")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    sys.path.insert(0, os.path.join(args.tree, "python"))
    mod = importlib.import_module(MODULE)
    from p0c_publish_fast_topk_ab import (
        REQ_ROWS_8K, amax8_varlen, build, fast_topk_path,
    )

    print("torch", torch.__version__,
          "device", torch.cuda.get_device_name(0), flush=True)
    cases = [("short_8k", REQ_ROWS_8K, 8384), ("long_128k", [181], 131072)]
    if args.case == "short":
        cases = cases[:1]
    elif args.case == "long":
        cases = cases[1:]
    res = {"module": MODULE, "tree": args.tree, "cases": {}}
    for name, req_rows, width in cases:
        r = case(mod, build, fast_topk_path, amax8_varlen, name, req_rows,
                 width)
        res["cases"][name] = r
        print(name, json.dumps(r, indent=1), flush=True)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump(res, fh, indent=1)
        print("wrote", args.out, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
