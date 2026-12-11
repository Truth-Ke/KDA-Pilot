"""CPU-only Gate 3 reduction (current candidate: P0c AOT publish).

Accepts either:
  - a JSON file: {"primary": name, "baseline": {"rounds": [...],
    "aa_rounds": [...]}, "candidate": {"rounds": [...]},
    "guard": {"name": ..., "baseline": [...], "candidate": [...]},
    "activation": {...}, "evidence": {...}}
  - a flat CSV with columns arm,round,metric,value (metric = primary name;
    arm in {baseline, baseline_aa, candidate}); guard metrics can be in a
    second CSV via --guard-csv.

Prints medians, noise band, deltas, and PASS/FAIL per the updated acceptance
(candidate delta >= max(0.5%, noise band); guard not worse than -noise band)
plus the policy 12 activation gate and the policy §7/§8 evidence gate (freeze
manifest, normalized rows, per-request records, OFF-ON-OFF order, post-timing
dispatch proof, memory/NUMA preflight and runtime records). Missing evidence
cannot pass unless --allow-missing-evidence is passed for a legacy input
(present-but-invalid records never pass). No GPU, no torch, standard library
only.
"""
import argparse
import json
import statistics
import sys


def med(xs):
    return statistics.median(xs)


def spread_pct(xs):
    m = med(xs)
    return 0.0 if not m else (max(xs) - min(xs)) / m * 100.0


def reduce_arm(base, aa, cand, target_pct=0.5):
    base_m, aa_m, cand_m = med(base), med(aa), med(cand)
    noise = max(abs(aa_m - base_m) / base_m * 100.0 if base_m else 0.0,
                spread_pct(base))
    delta = (base_m - cand_m) / base_m * 100.0 if base_m else 0.0
    return {
        "baseline_median": base_m,
        "baseline_aa_median": aa_m,
        "candidate_median": cand_m,
        "aa_delta_pct": (abs(aa_m - base_m) / base_m * 100.0) if base_m else 0.0,
        "baseline_spread_pct": spread_pct(base),
        "noise_band_pct": noise,
        "candidate_delta_pct": delta,
        "target_pct": target_pct,
        "pass": bool(delta >= max(target_pct, noise)),
    }


def load_json(path):
    d = json.load(open(path))
    primary = d.get("primary", "metric")
    base = d["baseline"]["rounds"]
    aa = d["baseline"].get("aa_rounds") or base
    cand = d["candidate"]["rounds"]
    guard = d.get("guard")
    activation = d.get("activation")
    evidence = d.get("evidence")
    return primary, base, aa, cand, guard, activation, evidence


def load_csv(path):
    import csv
    rows = list(csv.DictReader(open(path)))
    arms = {}
    for r in rows:
        arms.setdefault(r["arm"], []).append(float(r["value"]))
    need = ("baseline", "baseline_aa", "candidate")
    missing = [a for a in need if a not in arms]
    if missing:
        raise SystemExit(f"CSV missing arms {missing}; got {sorted(arms)}")
    return ("value", arms["baseline"], arms["baseline_aa"],
            arms["candidate"], None, None, None)


def _flag(name):
    return str(name).strip().lower() in ("off", "base", "baseline", "0",
                                         "false")


def _on(name):
    return str(name).strip().lower() in ("on", "candidate", "cand", "1",
                                         "true")


def check_evidence(ev, allow_missing):
    """Policy §7: freeze, rows, per-request, OFF-ON-OFF, post-timing proof."""
    if not ev:
        return (bool(allow_missing),
                "missing evidence block (policy §7); legacy inputs need "
                "--allow-missing-evidence")
    missing = [k for k in ("freeze", "normalized_rows", "per_request",
                           "order", "post_timing_dispatch", "memory")
               if not ev.get(k)]
    if missing:
        return bool(allow_missing), f"missing evidence fields {missing}"
    fr = ev.get("freeze")
    if isinstance(fr, dict):
        need = ("git_sha", "git_status", "patch_sha256", "start_sha256",
                "image", "torch", "maca", "mcoplib")
        miss = [k for k in need if not fr.get(k)]
        if miss:
            return False, f"freeze manifest missing {miss}"
    order = ev.get("order")
    if isinstance(order, str):
        order = order.replace("->", " ").replace(",", " ").split()
    if not isinstance(order, list) or len(order) < 6:
        return False, "order must list >=6 alternating arms"
    kinds = []
    for x in order:
        if _flag(x):
            kinds.append("off")
        elif _on(x):
            kinds.append("on")
        else:
            return False, f"unknown order entry {x!r}"
    if any(kinds[i] == kinds[i + 1] for i in range(len(kinds) - 1)):
        return False, "order is not alternating (policy §7.5)"
    if kinds.count("off") < 3 or kinds.count("on") < 3:
        return False, "order needs >=3 OFF and >=3 ON fresh rounds"
    pd = ev.get("post_timing_dispatch") or {}
    ba = pd.get("baseline") or {}
    ca = pd.get("candidate") or {}
    try:
        dispatch_ok = (bool(ba.get("proof")) and bool(ca.get("proof"))
                       and int(ba.get("hits", -1)) == 0
                       and int(ca.get("hits", 0)) > 0)
    except (TypeError, ValueError):
        dispatch_ok = False
    if not dispatch_ok:
        return (False,
                "post-timing dispatch proof missing/invalid (policy §7.4)")
    mem = ev.get("memory")
    if not isinstance(mem, dict):
        return False, "missing policy §8 memory block"
    need_m = ("numactl_hardware", "cgroup_memory_max", "free_g",
              "numastat_m", "numastat_server")
    miss_m = [k for k in need_m if not mem.get(k)]
    if miss_m:
        return False, f"memory records missing {miss_m}"
    try:
        headroom = float(mem.get("min_node_headroom_pct"))
    except (TypeError, ValueError):
        return False, "memory.min_node_headroom_pct missing"
    if headroom < 10.0:
        return (False,
                f"single-node headroom {headroom}% < 10% (policy §8)")
    if mem.get("oom_kill"):
        return False, "host OOM recorded during the run"
    return True, "policy §7/§8 evidence complete"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--guard-csv", default="")
    ap.add_argument("--target-pct", type=float, default=0.5)
    ap.add_argument("--allow-missing-activation", action="store_true")
    ap.add_argument("--allow-missing-evidence", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    if args.input.endswith(".json"):
        primary, base, aa, cand, guard, activation, evidence = \
            load_json(args.input)
    else:
        primary, base, aa, cand, guard, activation, evidence = \
            load_csv(args.input)

    res = {"primary": primary, "n": {"baseline": len(base),
            "baseline_aa": len(aa), "candidate": len(cand)}}
    res["primary_result"] = reduce_arm(base, aa, cand, args.target_pct)

    if guard:
        res["guard"] = reduce_arm(guard["baseline"],
                                  guard["baseline"], guard["candidate"],
                                  args.target_pct)
        res["guard"]["name"] = guard.get("name", "guard")
        res["guard_pass"] = res["guard"]["candidate_delta_pct"] >= \
            -max(args.target_pct, res["guard"]["noise_band_pct"])

    res["overall_pass"] = bool(res["primary_result"]["pass"] and
                               res.get("guard_pass", True))
    # policy 12: an arm without activation proof is invalid.
    res["activation"] = activation
    if activation:
        ba = activation.get("baseline", {})
        ca = activation.get("candidate", {})
        act_ok = (bool(ba.get("proof")) and bool(ca.get("proof"))
                  and int(ca.get("hits", 0)) > 0
                  and int(ba.get("hits", -1)) == 0)
        res["activation_pass"] = act_ok
        res["activation_note"] = (
            "policy 12: baseline zero hits, candidate positive hits")
    else:
        res["activation_pass"] = bool(args.allow_missing_activation)
        res["activation_note"] = (
            "missing activation evidence; invalid unless "
            "--allow-missing-activation")
    # policy §7: missing freeze/rows/per-request/order/post-timing proof is
    # incomplete evidence and cannot pass (legacy inputs need the flag).
    ev_ok, ev_note = check_evidence(evidence, args.allow_missing_evidence)
    res["evidence"] = evidence
    res["evidence_pass"] = ev_ok
    res["evidence_note"] = ev_note
    res["overall_pass"] = bool(res["overall_pass"] and res["activation_pass"]
                               and res["evidence_pass"])
    print(json.dumps(res, indent=1))
    if args.out:
        json.dump(res, open(args.out, "w"), indent=1)
        print("wrote", args.out, file=sys.stderr)
    return 0 if res["overall_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
