#!/usr/bin/env python3
"""Frozen-workload schema and invariant validation.

The manifest (`bench/workload_manifest.json`) pins the captured workload's
row set, call totals, shape/dtype/stride contract, tolerance and regime labels.
Any run whose workloads differ from this manifest — including a silently
dropped high-frequency row — is invalid.

    python bench/validate_workloads.py [--workloads PATH] [--manifest PATH] [--self-test]

`validate()` raises SystemExit with a specific message on the first violation.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
DEFAULT_WORKLOADS = BENCH_DIR / "workloads.json"
DEFAULT_MANIFEST = BENCH_DIR / "workload_manifest.json"


def load_manifest(path: Path = DEFAULT_MANIFEST) -> dict:
    return json.loads(path.read_text())


def _fail(message: str) -> None:
    raise SystemExit(f"workload validation failed: {message}")


def _shape_numel(shape: list[int]) -> int:
    total = 1
    for value in shape:
        total *= int(value)
    return total


def _validate_fallback_tensors(rid: str, xm: dict, rm: dict, wm: dict,
                                manifest: dict) -> None:
    """Synthetic fallback rows exercise the guarded baseline route: they must
    stay inside the hidden-size contract while relaxing bf16/contiguity."""
    for name, meta in (("x", xm), ("residual", rm), ("weight", wm)):
        if meta.get("kind") != "tensor":
            _fail(f"{rid}: {name} is not a tensor record")
        if meta.get("dtype") not in ("torch.bfloat16", "torch.float16"):
            _fail(f"{rid}: {name} dtype {meta.get('dtype')} is not bf16/fp16")
    if xm.get("dtype") != rm.get("dtype") or xm.get("dtype") != wm.get("dtype"):
        _fail(f"{rid}: x/residual/weight dtypes must match")
    if xm.get("shape") != rm.get("shape") or len(xm.get("shape", [])) != 2:
        _fail(f"{rid}: fallback x/residual must be equal 2-D shapes")
    M, N = xm["shape"]
    if int(N) != manifest["hidden"]:
        _fail(f"{rid}: hidden {N} != {manifest['hidden']}")
    if wm.get("shape") != [int(N)] or wm.get("stride") != [1]:
        _fail(f"{rid}: fallback weight must be a 1-D unit-stride tensor of N")
    for name, meta in (("x", xm), ("residual", rm)):
        stride = [int(v) for v in meta.get("stride", [])]
        if meta.get("is_contiguous"):
            if stride != [int(N), 1]:
                _fail(f"{rid}: contiguous {name} stride must be [{N}, 1]")
        else:
            if len(stride) != 2 or stride[1] < 1 or stride[0] < (int(N) - 1) * stride[1] + 1:
                _fail(f"{rid}: invalid strided {name} layout {stride}")


def validate(rows: list[dict], manifest: dict) -> None:
    if not isinstance(rows, list):
        _fail("workloads must be a JSON list")
    if len(rows) != manifest["row_count"]:
        _fail(f"row count {len(rows)} != frozen {manifest['row_count']}")
    ids = [r.get("id") for r in rows]
    if len(set(ids)) != len(ids):
        _fail("duplicate workload ids")
    if any(not isinstance(i, str) or not i for i in ids):
        _fail("every workload needs a non-empty string id")

    production = [r for r in rows if r.get("production") is True]
    fallback = [r for r in rows if r.get("fallback_probe") is True]
    warmup = [r for r in rows
              if r.get("production") is False and not r.get("fallback_probe")]
    if len(production) != manifest["production_rows"]:
        _fail(f"production rows {len(production)} != {manifest['production_rows']}")
    if len(warmup) != manifest["warmup_only_rows"]:
        _fail(f"warmup-only rows {len(warmup)} != {manifest['warmup_only_rows']}")
    if len(fallback) != manifest.get("fallback_probe_rows", 0):
        _fail(f"fallback probe rows {len(fallback)} != "
              f"{manifest.get('fallback_probe_rows', 0)}")
    if {r["id"] for r in fallback} != set(manifest.get("fallback_probe_ids", [])):
        _fail("fallback probe id set differs from the frozen manifest")
    for r in fallback:
        if r.get("production") is not False:
            _fail(f"{r['id']}: a fallback probe row must not be production")
        if (r.get("observed_calls") != 0) or (r.get("warmup_calls") != 0):
            _fail(f"{r['id']}: synthetic fallback rows carry no captured calls")
    if {r["id"] for r in production} != set(manifest["production_ids"]):
        _fail("production id set differs from the frozen manifest")
    if {r["id"] for r in warmup} != set(manifest["warmup_ids"]):
        _fail("warmup-only id set differs from the frozen manifest")
    prod_calls = sum(int(r.get("observed_calls", 0)) for r in production)
    if prod_calls != manifest["production_calls"]:
        _fail(f"production calls {prod_calls} != {manifest['production_calls']}")
    total_calls = sum(int(r.get("observed_calls", 0)) + int(r.get("warmup_calls", 0))
                      for r in rows)
    if total_calls != manifest["total_captured_calls"]:
        _fail(f"total captured calls {total_calls} != {manifest['total_captured_calls']}")

    kinds = set()
    for r in fallback:
        t = r["tensors"]["arg.0"]
        if not t.get("is_contiguous"):
            kinds.add("strided")
        if t.get("dtype") == "torch.float16":
            kinds.add("fp16")
    if fallback and not {"strided", "fp16"} <= kinds:
        _fail("fallback probes must cover both a strided and an fp16 row")

    for r in rows:
        rid = r["id"]
        if r.get("function") != manifest["function"]:
            _fail(f"{rid}: function mismatch")
        if r.get("result") is not None:
            _fail(f"{rid}: in-place contract requires result=null")
        if r.get("observed_calls") != manifest["calls_by_id"].get(rid):
            _fail(f"{rid}: observed_calls differs from the manifest")
        if r.get("warmup_calls") != manifest["warmup_calls_by_id"].get(rid):
            _fail(f"{rid}: warmup_calls differs from the manifest")
        if not isinstance(r.get("seed"), int):
            _fail(f"{rid}: missing integer seed")
        if not r.get("source") or not r.get("scenario"):
            _fail(f"{rid}: missing source/scenario provenance")
        if r.get("tolerance") != manifest["tolerance"]:
            _fail(f"{rid}: tolerance differs from the frozen contract")
        if r.get("headline") != bool(r.get("production")):
            _fail(f"{rid}: headline flag must equal production flag")

        args = r.get("args")
        if not isinstance(args, list) or len(args) != 4:
            _fail(f"{rid}: args must be [x, residual, weight, eps]")
        eps = args[3]
        if not isinstance(eps, (int, float)) or isinstance(eps, bool):
            _fail(f"{rid}: eps must be a python scalar")
        if float(eps) != float(manifest["eps"]):
            _fail(f"{rid}: eps differs from the frozen contract")

        tensors = r.get("tensors") or {}
        try:
            xm, rm, wm = tensors["arg.0"], tensors["arg.1"], tensors["arg.2"]
        except KeyError:
            _fail(f"{rid}: tensors must contain arg.0/arg.1/arg.2")
        if r.get("fallback_probe"):
            _validate_fallback_tensors(rid, xm, rm, wm, manifest)
        else:
            for name, meta in (("x", xm), ("residual", rm), ("weight", wm)):
                if meta.get("kind") != "tensor":
                    _fail(f"{rid}: {name} is not a tensor record")
                if meta.get("dtype") != manifest["dtype"]:
                    _fail(f"{rid}: {name} dtype {meta.get('dtype')} != {manifest['dtype']}")
                if not meta.get("is_contiguous"):
                    _fail(f"{rid}: {name} must be contiguous")
        if xm.get("shape") != rm.get("shape"):
            _fail(f"{rid}: x/residual shapes differ")
        if len(xm.get("shape", [])) != 2 or len(wm.get("shape", [])) != 1:
            _fail(f"{rid}: expected 2-D x/residual and 1-D weight")
        M, N = xm["shape"]
        if int(N) != manifest["hidden"]:
            _fail(f"{rid}: hidden {N} != {manifest['hidden']}")
        if int(M) <= 0:
            _fail(f"{rid}: empty row set")
        if int(wm["shape"][0]) != int(N):
            _fail(f"{rid}: weight length != hidden size")
        if _shape_numel(wm["shape"]) != int(N):
            _fail(f"{rid}: weight numel != hidden size")
        if not r.get("fallback_probe"):
            if xm.get("stride") != [int(N), 1] or rm.get("stride") != [int(N), 1]:
                _fail(f"{rid}: x/residual stride must be [{N}, 1]")
        if wm.get("stride") != [1]:
            _fail(f"{rid}: weight stride must be [1]")
        if r.get("fallback_probe"):
            if r.get("regime") != "fallback":
                _fail(f"{rid}: fallback regime must be 'fallback'")
        else:
            regime = "decode" if int(M) <= 8 else "prefill"
            if r.get("regime") != regime:
                _fail(f"{rid}: regime {r.get('regime')!r} != {regime!r}")


def validate_file(path: Path = DEFAULT_WORKLOADS,
                  manifest: dict | None = None) -> dict:
    manifest = manifest or load_manifest()
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != manifest["workloads_sha256"]:
        _fail(f"{path} sha256 {sha} != frozen {manifest['workloads_sha256']}")
    rows = json.loads(raw)
    validate(rows, manifest)
    return manifest


def self_test() -> int:
    rows = json.loads(DEFAULT_WORKLOADS.read_text())
    manifest = load_manifest()
    try:
        validate(rows, manifest)
        print("  self-test baseline workload set OK")
    except SystemExit as exc:
        print(f"  self-test baseline workload set FAILED: {exc}")
        return 1

    def drop_m1(data):
        data.remove(next(r for r in data if r["tensors"]["arg.0"]["shape"][0] == 1))

    def change_tolerance(data):
        data[0]["tolerance"]["atol"] = 1.0

    def remove_regime(data):
        data[0].pop("regime", None)

    def change_shape(data):
        data[0]["tensors"]["arg.0"]["shape"][0] += 1

    def duplicate_id(data):
        data[1]["id"] = data[0]["id"]

    def change_dtype(data):
        data[0]["tensors"]["arg.0"]["dtype"] = "torch.float16"

    def set_result(data):
        data[0]["result"] = {"shape": [1, 4096]}

    def redistribute_warmup(data):
        # keep the aggregate total unchanged; only the per-row split moves
        moved = data[0]["warmup_calls"]
        data[0]["warmup_calls"] = 0
        data[1]["warmup_calls"] += moved

    def fallback_as_production(data):
        next(r for r in data if r.get("fallback_probe"))["production"] = True

    def drop_fallback(data):
        data.remove(next(r for r in data if r.get("fallback_probe")))

    cases = [
        ("dropped M=1 row", drop_m1),
        ("changed tolerance", change_tolerance),
        ("removed regime", remove_regime),
        ("changed shape", change_shape),
        ("duplicate id", duplicate_id),
        ("changed dtype", change_dtype),
        ("non-null result", set_result),
        ("redistributed warmup", redistribute_warmup),
        ("fallback as production", fallback_as_production),
        ("dropped fallback row", drop_fallback),
    ]
    ok = True
    for name, mutate in cases:
        bad = copy.deepcopy(rows)
        mutate(bad)
        try:
            validate(bad, manifest)
        except SystemExit:
            print(f"  self-test {name:22s} rejected OK")
        else:
            print(f"  self-test {name:22s} NOT rejected FAIL")
            ok = False
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workloads", type=Path, default=DEFAULT_WORKLOADS)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    validate_file(args.workloads, load_manifest(args.manifest))
    print(f"workloads OK: {args.workloads}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
