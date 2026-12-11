"""Gate 3 analysis for indexer-mask-topk-c550 (CPU only).

Reads bench_serving JSONs named `<group>_<config>_r<round>.json`, where
group in {8k, long} and config in {aa1, s1, s2, s12, aa2}, e.g.
8k_s1_r2.json.  For each group:

  * per-config median of output_throughput / median_tpot_ms / median_ttft_ms;
  * baseline = median over all aa1+aa2 rounds;
  * A/A band per metric = min..max of the per-round values of aa1+aa2
    (throughput band in % of the baseline median; TPOT/TTFT likewise);
  * pass = candidate median improvement >= 0.5% AND outside the A/A band
    (direction-aware: higher throughput / lower latency is better).

Usage:
  python scripts/gate3_analyze.py <dir> [--min-improvement 0.005]
"""
import argparse
import glob
import json
import os
import statistics
import sys

GROUPS = ("8k", "long")
CONFIGS = ("aa1", "s1", "s2", "s12", "aa2")
METRICS = (
    ("output_throughput", "higher"),
    ("median_tpot_ms", "lower"),
    ("median_ttft_ms", "lower"),
)


ROUND_MARK = "r"


def load_rounds(directory, group, config):
    files = sorted(glob.glob(os.path.join(
        directory, f"{group}_{config}_{ROUND_MARK}*.json")))
    rows = []
    for path in files:
        try:
            with open(path) as f:
                data = json.load(f)
        except Exception as exc:  # noqa: BLE001
            print(f"WARN: cannot read {path}: {exc}", file=sys.stderr)
            continue
        rec = {"file": os.path.basename(path)}
        for key, _ in METRICS:
            value = data.get(key)
            rec[key] = float(value) if value is not None else None
        rows.append(rec)
    return rows


def pct_change(candidate, baseline, direction):
    if not candidate or not baseline:
        return None
    change = (candidate / baseline - 1.0) * 100.0
    return change if direction == "higher" else -change


def round_index(row):
    name = row["file"]
    try:
        return int(name.rsplit(f"_{ROUND_MARK}", 1)[1].split(".")[0])
    except (IndexError, ValueError):
        return None


def paired_block(directory, group, candidate, min_improvement):
    """Pair candidate round i with aa1 round i; band from aa2 vs aa1."""
    base = {round_index(r): r for r in load_rounds(directory, group, "aa1")}
    cand = {round_index(r): r for r in load_rounds(directory, group, candidate)}
    idx = sorted(set(base) & set(cand))
    if not idx:
        return None
    out = {"pairs": len(idx), "rounds": idx, "metrics": {}}
    aa2 = {round_index(r): r for r in load_rounds(directory, group, "aa2")}
    aa_idx = sorted(set(base) & set(aa2))
    for key, direction in METRICS:
        changes = []
        for i in idx:
            if base[i][key] is None or cand[i][key] is None:
                continue
            changes.append(pct_change(cand[i][key], base[i][key], direction))
        band = []
        for i in aa_idx:
            if base[i][key] is None or aa2[i][key] is None:
                continue
            band.append(pct_change(aa2[i][key], base[i][key], direction))
        if not changes:
            continue
        median = statistics.median(changes)
        noise = max(0.0, max(band)) if band else None
        ok = median >= min_improvement * 100.0 and (
            noise is None or median >= noise)
        out["metrics"][key] = {
            "paired_median_change_pct": round(median, 2),
            "paired_changes_pct": [round(c, 2) for c in changes],
            "aa_paired_band_pct": None if not band else
            [round(min(band), 2), round(max(band), 2)],
            "aa_paired_noise_pct": None if noise is None else round(noise, 2),
            "pass": bool(ok),
        }
    return out


def analyze_group(directory, group, min_improvement):
    baseline_rows = load_rounds(directory, group, "aa1") + load_rounds(
        directory, group, "aa2")
    out = {"group": group, "configs": {}, "has_baseline": bool(baseline_rows)}
    if not baseline_rows:
        return out
    baseline = {}
    aa_band = {}
    aa_noise = {}
    for key, direction in METRICS:
        values = [r[key] for r in baseline_rows if r[key] is not None]
        if not values:
            baseline[key] = None
            aa_band[key] = (None, None)
            aa_noise[key] = None
            continue
        baseline[key] = statistics.median(values)
        # Direction-aware A/A band in % of the baseline median.  The noise
        # that a candidate must beat is the best baseline round's improvement
        # in the metric's good direction.
        rel = [(v / baseline[key] - 1.0) * 100.0 for v in values]
        aa_band[key] = (min(rel), max(rel))
        best = max(rel) if direction == "higher" else -min(rel)
        aa_noise[key] = max(0.0, best)
    out["baseline"] = baseline
    out["aa_band_pct"] = {k: v for k, v in aa_band.items()}
    out["aa_noise_pct"] = {k: v for k, v in aa_noise.items()}
    for config in CONFIGS:
        rows = load_rounds(directory, group, config)
        if not rows:
            continue
        rec = {"rounds": [r["file"] for r in rows], "metrics": {},
               "secondary_regressions": []}
        for key, direction in METRICS:
            values = [r[key] for r in rows if r[key] is not None]
            if not values or baseline[key] is None:
                rec["metrics"][key] = None
                passed = False
                continue
            median = statistics.median(values)
            change = pct_change(median, baseline[key], direction)
            band = aa_band[key]
            noise = aa_noise[key] or 0.0
            ok = (change is not None and change >= min_improvement * 100.0
                  and change >= noise)
            if key != "output_throughput" and change is not None \
                    and change < -noise:
                rec["secondary_regressions"].append(key)
            rec["metrics"][key] = {
                "median": median,
                "change_pct": None if change is None else round(change, 2),
                "aa_band_pct": [None if band[0] is None else round(band[0], 2),
                                None if band[1] is None else round(band[1], 2)],
                "aa_noise_pct": None if noise is None else round(noise, 2),
                "pass": ok,
            }
        primary = rec["metrics"].get("output_throughput")
        rec["pass"] = bool(primary and primary["pass"])
        rec["pass_basis"] = "output_throughput (primary)"
        rec["paired"] = paired_block(directory, group, config, min_improvement)
        if rec["paired"]:
            pm = rec["paired"]["metrics"].get("output_throughput")
            if pm:
                rec["paired_pass_throughput"] = pm["pass"]
        out["configs"][config] = rec
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("directory", help="directory with <group>_<config>_r*.json")
    ap.add_argument("--min-improvement", type=float, default=0.005)
    ap.add_argument("--round-mark", default="r",
                    help="round-file suffix: 'r' for cold-cache rounds, "
                         "'w' for warm shared-prefix rounds")
    args = ap.parse_args()
    global ROUND_MARK
    ROUND_MARK = args.round_mark
    out = {"min_improvement": args.min_improvement,
           "groups": [analyze_group(args.directory, g, args.min_improvement)
                      for g in GROUPS]}
    for group in out["groups"]:
        print(f"== group {group['group']} ==")
        if not group["has_baseline"]:
            print("  no baseline rounds (need aa1/aa2 *_r*.json)")
            continue
        for key, direction in METRICS:
            b = group["baseline"].get(key)
            band = group["aa_band_pct"].get(key)
            noise = group["aa_noise_pct"].get(key)
            print(f"  baseline {key}: {b}  A/A band %: {band}  noise %: {noise}")
        for config, rec in group["configs"].items():
            extra = (f" secondary_regressions={rec['secondary_regressions']}"
                     if rec.get("secondary_regressions") else "")
            paired = rec.get("paired")
            ptext = ""
            if paired:
                pm = paired["metrics"].get("output_throughput")
                if pm:
                    ptext = (f" paired_out={pm['paired_median_change_pct']}%"
                             f" noise={pm['aa_paired_noise_pct']}%"
                             f" pass={pm['pass']}")
            print(f"  {config}: pass={rec['pass']}{extra}{ptext}")
            for key, _ in METRICS:
                m = rec["metrics"].get(key)
                if m:
                    print(f"    {key}: median={m['median']} "
                          f"change={m['change_pct']}% "
                          f"band={m['aa_band_pct']} pass={m['pass']}")
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
