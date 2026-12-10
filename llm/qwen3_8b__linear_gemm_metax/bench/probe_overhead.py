"""Decompose the candidate's per-call cost: initialize()/metadata H2D vs kernel.

The NO-GO verdict is only useful if it names the right bound. "MCTlass is slow"
is not a bound. This script separates the two candidate explanations:

  (a) HOST/SETUP bound -- the per-call initialize() plus the metadata upload
      dominates, so hoisting setup out of the hot loop would rescue the kernel.
  (b) KERNEL bound   -- the launched kernel itself is slower than ATen's, so no
      amount of setup hoisting can rescue it.

It times five paths on identical tensors, with the same event+wall methodology
as bench/benchmark.py:

    baseline    torch.mm(x, weight.t(), out=o)          (deployed ATen kernel)
    full        linear_mctlass(x, weight, out)          (setup + run, as shipped)
    probe_full  mod.probe_full(...)                     (must match `full`)
    h2d         mod.probe_h2d(...)                      (metadata fill + 80B async H2D)
    setup       mod.probe_setup(...)                    (h2d + Arguments + initialize)
    run         mod.probe_run()                         (kernel ONLY, pre-initialized)

`run` is the decisive number: it is the candidate with initialize() hoisted out
of the loop entirely. If run-only is still far below baseline, explanation (b)
holds and (a) is ruled out by measurement, not by argument.

Also reports the launched grid and the tile row-utilization, and an HBM copy
roofline so the achieved bandwidth of each side can be compared.

    python bench/probe_overhead.py [--json out.json] [--trials 5]
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

TASK_ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = Path(__file__).resolve().parent
for p in (str(TASK_ROOT), str(BENCH_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from baseline.deployed_linear import linear_baseline  # noqa: E402
from solution import build  # noqa: E402
from solution.linear_mctlass import linear_candidate, kernel_info, grid_for  # noqa: E402

# Representative production shapes: the four decode_bs1 GEMMs (M=1), the
# mixed_concurrency8 pair (M=8), and the prefill sweep from small to large.
DEFAULT_SHAPES = [
    (1, 6144, 4096),
    (1, 4096, 4096),
    (1, 24576, 4096),
    (1, 4096, 12288),
    (8, 6144, 4096),
    (8, 4096, 12288),
    (181, 6144, 4096),
    (1291, 6144, 4096),
    (4501, 24576, 4096),
    (8192, 4096, 12288),
]


def time_us(fn, trials: int, inner_min: int = 8, inner_max: int = 4096,
            target_us: float = 3000.0) -> dict:
    """Same estimator as the benchmark: calibrate inner count to a target
    sample duration, then median over trials of (event us, wall us)/inner."""
    for _ in range(16):
        fn()
    torch.cuda.synchronize()

    inner = inner_min
    while True:
        torch.cuda.synchronize()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(inner):
            fn()
        e.record()
        e.synchronize()
        if s.elapsed_time(e) * 1000.0 >= target_us or inner >= inner_max:
            break
        inner = min(inner * 2, inner_max)

    ev, wl = [], []
    for _ in range(trials):
        torch.cuda.synchronize()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        w0 = time.perf_counter()
        s.record()
        for _ in range(inner):
            fn()
        e.record()
        e.synchronize()
        w1 = time.perf_counter()
        ev.append(s.elapsed_time(e) * 1000.0 / inner)
        wl.append((w1 - w0) * 1e6 / inner)
    return {
        "event_us": statistics.median(ev),
        "wall_us": statistics.median(wl),
        "event_min_us": min(ev),
        "wall_min_us": min(wl),
        "inner": inner,
        "trials": trials,
    }


def hbm_roofline(device: torch.device, mib: int = 256) -> dict:
    """Achievable HBM bandwidth from a large device-to-device copy."""
    n = mib * 1024 * 1024 // 2
    src = torch.empty(n, device=device, dtype=torch.bfloat16)
    dst = torch.empty(n, device=device, dtype=torch.bfloat16)
    src.normal_()
    t = time_us(lambda: dst.copy_(src), trials=3, inner_min=4, inner_max=64,
                target_us=20000.0)
    bytes_moved = 2 * n * 2  # read + write
    return {
        "copy_mib": mib,
        "event_us": t["event_us"],
        "gb_per_s": bytes_moved / (t["event_us"] * 1e-6) / 1e9,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--json", type=Path)
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--shapes", type=str, default=None,
                    help="comma-separated M:N:K triples; default is a representative set")
    args = ap.parse_args()

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.set_grad_enabled(False)

    shapes = DEFAULT_SHAPES
    if args.shapes:
        shapes = [tuple(int(v) for v in tok.split(":")) for tok in args.shapes.split(",")]

    mod = build.load(device.index if device.index is not None else torch.cuda.current_device())
    info = kernel_info()
    roof = hbm_roofline(device)
    print(f"kernel: {info}")
    print(f"HBM copy roofline: {roof['gb_per_s']:.1f} GB/s "
          f"({roof['copy_mib']} MiB copy, {roof['event_us']:.1f} us)")
    print()

    rows = []
    hdr = (f"{'M':>5} {'N':>6} {'K':>6} | {'base_ev':>8} {'full_ev':>8} {'run_ev':>8} "
           f"{'setup_ev':>8} {'h2d_ev':>7} | {'base_wl':>8} {'full_wl':>8} {'run_wl':>8} "
           f"{'setup_wl':>8} | {'full_sp':>7} {'run_sp':>7} {'CTAs':>6} {'rowuse':>7}")
    print(hdr)
    for (M, N, K) in shapes:
        gen = torch.Generator(device=device).manual_seed(7)
        x = torch.randn((M, K), device=device, dtype=torch.bfloat16, generator=gen)
        w = torch.randn((N, K), device=device, dtype=torch.bfloat16, generator=gen)
        ob = torch.empty((M, N), device=device, dtype=torch.bfloat16)
        oc = torch.empty((M, N), device=device, dtype=torch.bfloat16)
        op = torch.empty((M, N), device=device, dtype=torch.bfloat16)

        # --- semantic cross-checks: the refactor must not have changed anything ---
        # A synchronize is REQUIRED between two candidate calls that target
        # DIFFERENT output tensors. The candidate keeps ONE shared pinned host
        # metadata block and uploads it with mcMemcpyAsync; overwriting that
        # host block before the previous async copy has drained retargets the
        # previous launch. See `no_sync_reuse_safe` below, which measures this
        # deliberately instead of leaving it as a comment.
        ob.fill_(float("nan")); oc.fill_(float("nan")); op.fill_(float("nan"))
        linear_baseline(x, w, ob)
        torch.cuda.synchronize()
        linear_candidate(x, w, oc)
        torch.cuda.synchronize()
        mod.probe_full(x, w, op)
        torch.cuda.synchronize()
        full_matches_shipped = bool(torch.equal(oc, op))

        # Deliberate hazard test: two back-to-back candidate calls with
        # different destinations and NO intervening sync. This is the pattern
        # a real eager serving loop produces (consecutive linear layers).
        oh1 = torch.full((M, N), float("nan"), device=device, dtype=torch.bfloat16)
        oh2 = torch.full((M, N), float("nan"), device=device, dtype=torch.bfloat16)
        linear_candidate(x, w, oh1)
        linear_candidate(x, w, oh2)
        torch.cuda.synchronize()
        no_sync_reuse_safe = bool(torch.equal(oh1, ob) and torch.equal(oh2, ob))
        del oh1, oh2
        # run()-only replay must also be correct, otherwise the run-only timing
        # would be measuring a kernel that is not doing the work.
        op.fill_(float("nan"))
        mod.probe_setup(x, w, op)
        mod.probe_run()
        torch.cuda.synchronize()
        run_only_correct = bool(torch.allclose(op.float(), oc.float(), atol=7e-2, rtol=2e-2))

        t_base = time_us(lambda: linear_baseline(x, w, ob), args.trials)
        t_full = time_us(lambda: linear_candidate(x, w, oc), args.trials)
        t_pfull = time_us(lambda: mod.probe_full(x, w, op), args.trials)
        t_h2d = time_us(lambda: mod.probe_h2d(x, w, oc), args.trials)
        t_setup = time_us(lambda: mod.probe_setup(x, w, oc), args.trials)
        mod.probe_setup(x, w, oc)
        torch.cuda.synchronize()
        t_run = time_us(lambda: mod.probe_run(), args.trials)

        gx, gy, gz = grid_for(M, N, K)
        ctas = gx * gy * gz
        tile_m = info["threadblock_tile"][0]
        row_use = M / (gy * tile_m)
        b_bytes = N * K * 2
        run_bw = b_bytes / (t_run["event_us"] * 1e-6) / 1e9
        base_bw = b_bytes / (t_base["event_us"] * 1e-6) / 1e9
        # Compulsory-traffic lower bound with no L2 reuse: every M-tile row
        # re-reads B, every N-tile column re-reads A, D is written once. For
        # decode (grid_y == 1) this collapses to the weight bytes above.
        min_traffic = gy * N * K * 2 + gx * M * K * 2 + M * N * 2
        run_bw_t = min_traffic / (t_run["event_us"] * 1e-6) / 1e9
        base_bw_t = min_traffic / (t_base["event_us"] * 1e-6) / 1e9

        row = {
            "M": M, "N": N, "K": K,
            "baseline": t_base, "full": t_full, "probe_full": t_pfull,
            "h2d": t_h2d, "setup": t_setup, "run_only": t_run,
            "grid": [gx, gy, gz], "ctas": ctas,
            "tile_row_utilization": row_use,
            "wasted_row_capacity_pct": 100.0 * (1.0 - row_use),
            "weight_bytes": b_bytes,
            "min_traffic_bytes": min_traffic,
            "run_only_achieved_gb_s": run_bw,
            "baseline_achieved_gb_s": base_bw,
            "run_only_min_traffic_gb_s": run_bw_t,
            "baseline_min_traffic_gb_s": base_bw_t,
            "roofline_gb_s": roof["gb_per_s"],
            "full_event_speedup": t_base["event_us"] / t_full["event_us"],
            "full_wall_speedup": t_base["wall_us"] / t_full["wall_us"],
            "run_only_event_speedup": t_base["event_us"] / t_run["event_us"],
            "run_only_wall_speedup": t_base["wall_us"] / t_run["wall_us"],
            "setup_wall_us": t_setup["wall_us"],
            "setup_share_of_full_wall": t_setup["wall_us"] / t_full["wall_us"],
            "setup_share_of_full_event": t_setup["event_us"] / t_full["event_us"],
            "full_matches_shipped": full_matches_shipped,
            "run_only_correct": run_only_correct,
            "no_sync_reuse_safe": no_sync_reuse_safe,
        }
        rows.append(row)
        print(f"{M:5d} {N:6d} {K:6d} | {t_base['event_us']:8.2f} {t_full['event_us']:8.2f} "
              f"{t_run['event_us']:8.2f} {t_setup['event_us']:8.2f} {t_h2d['event_us']:7.2f} | "
              f"{t_base['wall_us']:8.2f} {t_full['wall_us']:8.2f} {t_run['wall_us']:8.2f} "
              f"{t_setup['wall_us']:8.2f} | {row['full_wall_speedup']:7.3f} "
              f"{row['run_only_wall_speedup']:7.3f} {ctas:6d} {100*row_use:6.2f}%")
        if not (full_matches_shipped and run_only_correct):
            print(f"  !! SEMANTIC CHECK FAILED full_matches={full_matches_shipped} "
                  f"run_only_correct={run_only_correct}")
        del x, w, ob, oc, op
        torch.cuda.empty_cache()

    report = {
        "task": TASK_ROOT.name,
        "device": torch.cuda.get_device_name(device),
        "torch": torch.__version__,
        "kernel_info": info,
        "hbm_roofline": roof,
        "all_semantic_checks_ok": all(r["full_matches_shipped"] and r["run_only_correct"] for r in rows),
        "no_sync_reuse_unsafe_rows": [
            {"M": r["M"], "N": r["N"], "K": r["K"]} for r in rows if not r["no_sync_reuse_safe"]
        ],
        "rows": rows,
    }
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n")

    print("\n--- decomposition ---")
    for r in rows:
        print(f"M={r['M']:5d} N={r['N']:6d} K={r['K']:6d}  "
              f"setup={r['setup']['wall_us']:7.2f}us wall "
              f"({100*r['setup_share_of_full_wall']:5.1f}% of full wall, "
              f"{100*r['setup_share_of_full_event']:5.1f}% of full event)  "
              f"run-only speedup wall={r['run_only_wall_speedup']:.3f} "
              f"event={r['run_only_event_speedup']:.3f}  "
              f"BW run={r['run_only_achieved_gb_s']:7.1f} base={r['baseline_achieved_gb_s']:7.1f} GB/s")
    unsafe = report["no_sync_reuse_unsafe_rows"]
    print(f"\nshared-pinned-metadata reuse hazard: {len(unsafe)}/{len(rows)} shapes produce a "
          f"WRONG result when two candidate calls with different destinations are issued "
          f"back-to-back with no intervening synchronize.")
    if unsafe:
        print("  affected: " + ", ".join(f"{r['M']}x{r['N']}x{r['K']}" for r in unsafe))
    return 0 if report["all_semantic_checks_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
