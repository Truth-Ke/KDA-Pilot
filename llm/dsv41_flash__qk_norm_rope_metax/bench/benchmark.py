#!/usr/bin/env python3
"""In-process ABBA benchmark: candidate chain vs the deployed chain.

Both arms run in one process on the same buffers and one shared burst per
workload. Windows are device-time event spans with the MACA event-unit
calibration (the platform's `elapsed_time` returns microseconds, not ms;
the scale is measured and recorded, never assumed). Every workload records
raw window arrays, the shared burst and its two calibration minima, the XCORE
clock before/after, and the A/A noise measured from the same-arm windows.

Writes runs/<run_id>/benchmark.json (the stage wrapper adds the hash chain).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eval import cases, deployed  # noqa: E402
from src import candidate  # noqa: E402

WINDOW_FLOOR_MS = 2.0
ABBA_GROUPS = 8
AA_THRESHOLD_PCT = 3.0

# Roofline constants (C550 datasheet; achievable BW from the MetaX-KernelWiki
# measured C500 d2d copy: 679 GB/s one-way => 1358 GB/s read+write).
HBM_MIXED_GBPS = 1358.0
HBM_READ_GBPS = 1558.0
PEAK_BF16_TFLOPS = 280.0
PEAK_INT8_TOPS = 560.0
LAUNCH_FLOOR_US = 6.7  # C500 burst launch throughput (platform doc)


def traffic_bytes(chain: str, m: int, write_back: bool) -> tuple[int, int, int]:
    """(candidate_bytes, deployed_bytes, flops) for one layer at M tokens."""
    if chain == "kvchain":
        row = 512 * 2
        # Mandatory traffic: read kv + paged cache write + per-token RoPE
        # table read (64 fp32) + positions + weight.
        cand = m * row * 2 + 512 * 2 + m * 64 * 4 + m * 8
        if write_back:
            cand += m * row  # optional in-place kv write (not needed at pool)
        base = m * row * 6 + 512 * 2 + m * 64 * 4 + m * 8  # copy+norm+store
        flops = m * (4 * 512 + 6 * 32)                  # norm + rope
    elif chain == "qlora":
        cand = m * 1280 * 2 + m * 1280 + m * 4 + 1280 * 2
        base = m * 1280 * 2 * 3 + m * 1280 + m * 4 + 1280 * 2  # rmsnorm r/w + quant read + xq/scale
        flops = m * (4 * 1280 + 2 * 1280)               # norm + quant
    else:
        raise ValueError(chain)
    return cand, base, flops


def roofline(chain: str, m: int, measured_ms: float, base_ms: float,
             write_back: bool, floor_ms: float | None = None,
             noop_ms: float | None = None) -> dict:
    cand_b, base_b, flops = traffic_bytes(chain, m, write_back)
    mem_ms = cand_b / (HBM_MIXED_GBPS * 1e9) * 1e3
    cmp_ms = flops / (PEAK_BF16_TFLOPS * 1e12) * 1e3
    roof_ms = max(mem_ms, cmp_ms)
    # Regime: the launch floor is the measured minimal *same-traffic* kernel
    # at the candidate's grid/warps. When the ideal traffic time is a
    # meaningful fraction of that floor the shape is bandwidth-bound and the
    # bandwidth roofline is the reference; otherwise it is launch-bound and
    # the measured floor is the reference.
    if floor_ms is not None and roof_ms >= 0.5 * floor_ms:
        regime = "compute-bound" if cmp_ms > mem_ms else "bandwidth-bound"
    elif floor_ms is None and roof_ms >= 0.01:
        regime = "compute-bound" if cmp_ms > mem_ms else "bandwidth-bound"
    else:
        regime = "launch/latency-bound"
    bound = regime
    base_roof = max(base_b / (HBM_MIXED_GBPS * 1e9) * 1e3,
                    flops / (PEAK_BF16_TFLOPS * 1e12) * 1e3)
    return {
        "regime": regime,
        "candidate_bytes": cand_b,
        "deployed_bytes": base_b,
        "flops": flops,
        "arithmetic_intensity_flop_per_byte": round(flops / cand_b, 4),
        "achievable_bw_gbps": HBM_MIXED_GBPS,
        "peak_bf16_tflops": PEAK_BF16_TFLOPS,
        "peak_int8_tops": PEAK_INT8_TOPS,
        "roofline_ms": round(roof_ms, 8),
        "deployed_roofline_ms": round(base_roof, 8),
        "achieved_ms": round(measured_ms, 8),
        "achieved_bw_gbps": round(cand_b / (measured_ms * 1e-3) / 1e9, 2),
        "util_pct": round(100.0 * roof_ms / measured_ms, 2),
        "deployed_util_pct": round(100.0 * base_roof / base_ms, 2),
        "bound": bound,
        "launch_floor_ms": (round(floor_ms, 8) if floor_ms is not None else None),
        "noop_floor_ms": (round(noop_ms, 8) if noop_ms is not None else None),
        "launch_floor_us_reference": LAUNCH_FLOOR_US,
        "overhead_vs_launch_floor_pct": (
            round(100.0 * floor_ms / measured_ms, 2) if floor_ms else None),
        "util_meaningful": regime != "launch/latency-bound",
        "util_vs_traffic_floor_pct": (
            round(100.0 * floor_ms / measured_ms, 2) if floor_ms else None),
        "util_vs_noop_floor_pct": (
            round(100.0 * noop_ms / measured_ms, 2) if noop_ms else None),
        "regime_util_pct": (round(100.0 * floor_ms / measured_ms, 2)
                            if regime == "launch/latency-bound" and floor_ms
                            else round(100.0 * roof_ms / measured_ms, 2)),
        "target_util_pct": 85.0,
        "min_util_pct": 70.0,
        "regime_note": (
            "decode-size tensors: minimal traffic/BW is below the measured "
            "launch floor, so roofline utilization is not meaningful; the "
            "reference is the measured launch floor and the optimization "
            "target is launch count / fixed overhead / streams"
            if regime == "launch/latency-bound" else
            "roofline utilization is meaningful at this shape"),
    }


def measure_fn_floor(tb: "TimeBase", fn, use_graph: bool = True) -> float:
    """Measured per-call time of a minimal kernel (graph or eager)."""
    if use_graph:
        burst, arm = calibrate_graph(tb, fn)
        if arm is not None:
            wins = [tb.window_ms(arm, 1)[0] for _ in range(8)]
            return statistics.median([w / arm.burst for w in wins])
    burst = calibrate(tb, fn)
    wins = [tb.window_ms(fn, burst)[0] for _ in range(8)]
    return statistics.median([w / burst for w in wins])


def measure_launch_floor(tb: "TimeBase", grid_n: int, num_warps: int,
                         use_graph: bool = True) -> float:
    """Measured empty-launch floor with the candidate's grid and warps."""
    grid_n = max(grid_n, 1)
    x = torch.zeros(grid_n, device="cuda", dtype=torch.float32)
    return measure_fn_floor(tb, lambda: candidate.noop_launch(x, grid_n, num_warps),
                            use_graph)


def read_clock() -> tuple[float | None, str | None]:
    """Read the visibility-selected XCORE clock through the KDA CLI."""
    kda_root = os.environ.get("KDA_ROOT")
    device = os.environ.get("KDA_DEVICE")
    if not kda_root:
        return None, None
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as fh:
        path = fh.name
    try:
        cmd = [sys.executable, os.path.join(kda_root, "scripts", "kda.py"), "clock",
               "--platform", "metax", "--output", path]
        if device is not None:
            cmd += ["--device", str(device)]
        subprocess.run(cmd, check=True, capture_output=True, timeout=60)
        doc = json.load(open(path, encoding="utf-8"))
        sel = doc.get("selected_device")
        if sel is None:
            devs = doc.get("devices") or []
            if not devs:
                return None, None
            sel = devs[int(device)] if device and int(device) < len(devs) else devs[0]
        mhz = sel.get("xcore_mhz")
        return (float(mhz) if mhz is not None else None), sel.get("xcore_state")
    except Exception:
        return None, None
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def ensure_boost(fn, timeout_s: float = 20.0) -> tuple[float | None, str | None]:
    """Keep the measured workload running until two boost samples are seen."""
    deadline = time.time() + timeout_s
    good = 0
    last = (None, None)
    while time.time() < deadline:
        for _ in range(64):
            fn()
        torch.cuda.synchronize()
        last = read_clock()
        if last[1] == "boost":
            good += 1
            if good >= 2:
                return last
        else:
            good = 0
        time.sleep(0.2)
    return last


def boost_wait(fn, timeout_s: float = 3.0) -> tuple[float | None, str | None]:
    """Bounded re-warm before a workload; the global prewarm already ran."""
    last = read_clock()
    if last[1] == "boost":
        return last
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        for _ in range(64):
            fn()
        torch.cuda.synchronize()
        last = read_clock()
        if last[1] == "boost":
            break
    return last


class TimeBase:
    """Device-event windows with the platform unit scale measured once."""

    def __init__(self):
        self.mode = "wall"
        self.scale = 1.0
        x = torch.zeros(1024, device="cuda", dtype=torch.float32)
        for _ in range(20):
            x.add_(1.0)
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        wall0 = time.perf_counter()
        start.record()
        for _ in range(2000):
            x.add_(1.0)
        end.record()
        torch.cuda.synchronize()
        wall_ms = (time.perf_counter() - wall0) * 1000.0
        ev = start.elapsed_time(end)
        if ev > 0:
            scale = wall_ms / ev
            # This SDK's event timer may report ms (scale ~1) or us
            # (scale ~1e-3); either way use the device span. Outside both
            # bands the event timer is unusable and the synchronized wall
            # burst is the fallback.
            if 0.5e-3 <= scale <= 2.0e-3:
                self.mode = "event_us"
                self.scale = 1e-3
            elif 0.5 <= scale <= 2.0:
                self.mode = "event_ms"
                self.scale = 1.0
            else:
                self.mode = "wall"

    def window_ms(self, fn, burst: int) -> tuple[float, float]:
        """Return (window_ms, wall_ms) for a synchronized burst."""
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        wall0 = time.perf_counter()
        start.record()
        for _ in range(burst):
            fn()
        end.record()
        torch.cuda.synchronize()
        wall_ms = (time.perf_counter() - wall0) * 1000.0
        ev = start.elapsed_time(end)
        if self.mode.startswith("event") and ev > 0:
            return ev * self.scale, wall_ms
        return wall_ms, wall_ms


def calibrate(tb: TimeBase, fn, floor_ms: float = WINDOW_FLOOR_MS,
              start: int = 16, limit: int = 65536) -> int:
    """Smallest burst whose slowest of 3 windows reaches the floor.

    The first window after an idle gap is discarded (platform guide: it can
    be ~1 ms of fixed cost); calibration uses the minimum of three windows so
    a lucky first measurement cannot set a burst that later falls below the
    floor.
    """
    burst = start
    fn()
    torch.cuda.synchronize()
    while burst <= limit:
        tb.window_ms(fn, burst)  # discard first window
        wins = [tb.window_ms(fn, burst)[0] for _ in range(3)]
        if min(wins) >= floor_ms:
            return burst
        burst *= 2
    return limit


GRAPH_MODE = os.environ.get("QK_BENCH_GRAPH", "1") == "1"
# Unguarded shapes run the deployed kernels in both arms; allow a 1% band
# for cross-arm drift (A/A measures within-arm noise only).
UNGUARDED_TOL_PCT = 1.0


class GraphArm:
    """A CUDA graph holding `burst` sequential candidate/deployed calls.

    Production decode replays a captured graph, so graph replay is the
    production-faithful measurement: it removes the host launch overhead that
    dominates an eager microbenchmark at decode sizes.
    """

    def __init__(self, fn, burst: int):
        self.burst = burst
        for _ in range(2):
            fn()
        torch.cuda.synchronize()
        self.g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.g):
            for _ in range(burst):
                fn()

    def __call__(self):
        self.g.replay()


def calibrate_graph(tb: "TimeBase", fn, floor_ms: float = WINDOW_FLOOR_MS,
                    start: int = 128, limit: int = 8192) -> tuple[int, object | None]:
    """Smallest captured burst whose slowest of 3 replays reaches the floor."""
    burst = start
    while burst <= limit:
        try:
            arm = GraphArm(fn, burst)
        except Exception as exc:  # noqa: BLE001 - recorded, fall back to eager
            print(f"graph capture failed at burst={burst}: {type(exc).__name__}: {exc}")
            return 0, None
        tb.window_ms(arm, 1)
        wins = [tb.window_ms(arm, 1)[0] for _ in range(3)]
        if min(wins) >= floor_ms:
            return burst, arm
        burst *= 2
    return limit, arm


def measure_workload(tb: TimeBase, base_fn, cand_fn, launches: dict,
                     use_graph: bool = True) -> dict:
    graph_used = False
    base_arm = cand_arm = None
    if use_graph:
        bmin_base, base_arm = calibrate_graph(tb, base_fn)
        if base_arm is not None:
            bmin_cand, cand_arm = calibrate_graph(tb, cand_fn)
        if base_arm is None or cand_arm is None:
            base_arm = cand_arm = None
        else:
            graph_used = True
    if graph_used:
        bmin_base = max(bmin_base, 1)
        bmin_cand = max(bmin_cand, 1)
        burst = max(bmin_base, bmin_cand, base_arm.burst, cand_arm.burst)
        if base_arm.burst != burst:
            base_arm = GraphArm(base_fn, burst)
        if cand_arm.burst != burst:
            cand_arm = GraphArm(cand_fn, burst)
        base_run, cand_run = base_arm, cand_arm
        per_window_calls = burst
        base_fn()
        cand_fn()
        torch.cuda.synchronize()
        clock_before, state_before = boost_wait(cand_fn)
    else:
        bmin_base = calibrate(tb, base_fn)
        bmin_cand = calibrate(tb, cand_fn)
        burst = max(bmin_base, bmin_cand)
        # Warm both arms with the shared burst after calibration; if a window
        # falls below the floor, raise the shared burst and re-check.
        base_fn()
        cand_fn()
        torch.cuda.synchronize()
        for _ in range(5):
            tb.window_ms(base_fn, burst)
            tb.window_ms(cand_fn, burst)
            wb = min(tb.window_ms(base_fn, burst)[0] for _ in range(3))
            wc = min(tb.window_ms(cand_fn, burst)[0] for _ in range(3))
            if min(wb, wc) >= WINDOW_FLOOR_MS:
                break
            burst *= 2
        base_run, cand_run = base_fn, cand_fn
        per_window_calls = burst
        clock_before, state_before = boost_wait(cand_fn)

    base_windows, cand_windows = [], []
    aa_base, aa_cand = [], []
    for _ in range(ABBA_GROUPS):
        a1, _ = tb.window_ms(base_run, per_window_calls if not graph_used else 1)
        b1, _ = tb.window_ms(cand_run, per_window_calls if not graph_used else 1)
        b2, _ = tb.window_ms(cand_run, per_window_calls if not graph_used else 1)
        a2, _ = tb.window_ms(base_run, per_window_calls if not graph_used else 1)
        base_windows += [a1, a2]
        cand_windows += [b1, b2]
        aa_base.append(abs(a1 - a2) / (0.5 * (a1 + a2)) * 100.0)
        aa_cand.append(abs(b1 - b2) / (0.5 * (b1 + b2)) * 100.0)

    clock_after, state_after = read_clock()
    base_percall = [w / per_window_calls for w in base_windows]
    cand_percall = [w / per_window_calls for w in cand_windows]
    med_base = statistics.median(base_percall)
    med_cand = statistics.median(cand_percall)
    return {
        "median_ms": med_cand,
        "min_ms": min(cand_percall),
        "max_ms": max(cand_percall),
        "samples": cand_percall,
        "window_ms": cand_windows,
        "baseline_median_ms": med_base,
        "baseline_min_ms": min(base_percall),
        "baseline_max_ms": max(base_percall),
        "baseline_samples": base_percall,
        "baseline_window_ms": base_windows,
        "aa_measured_pct": max(statistics.median(aa_base), statistics.median(aa_cand)),
        "aa_threshold_pct": AA_THRESHOLD_PCT,
        "speedup": med_base / med_cand if med_cand else 0.0,
        "burst": burst,
        "burst_candidate_min": bmin_cand,
        "burst_baseline_min": bmin_base,
        "kernel_launches_per_call": launches,
        "clock_before_mhz": clock_before,
        "clock_after_mhz": clock_after,
        "clock_state_before": state_before,
        "clock_state_after": state_after,
        "event_time_mode": tb.mode,
        "graph_replay": graph_used,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", type=int, default=None)
    args = ap.parse_args()

    torch.cuda.init()
    props = torch.cuda.get_device_properties(0)
    pci = str(getattr(props, "pci_bus_id", "")) or "unknown"
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")

    print("deployed self-check:", json.dumps(deployed.self_check()))
    deployed.warmup()

    # Compile the candidate kernels once, outside every timed region.
    probe = cases.build_case(15)
    candidate.kv_norm_rope_store(
        probe["kv"], probe["kv_weight"], cases.EPS,
        probe["cos_sin"], probe["positions"],
        probe["swa_cache"], probe["swa_loc"], probe["page_size"])
    candidate.rmsnorm_quant_int8(probe["q_lora"], probe["q_lora_weight"], cases.EPS)
    torch.cuda.synchronize()

    tb = TimeBase()
    print("event time mode:", tb.mode, "scale:", tb.scale)

    # One global boost ramp before the matrix; per-workload checks are bounded.
    warm = cases.build_case(15)
    def _prewarm():
        deployed.qk_rope_chain(warm)
        candidate.kv_norm_rope_store(
            warm["kv"], warm["kv_weight"], cases.EPS,
            warm["cos_sin"], warm["positions"],
            warm["swa_cache"], warm["swa_loc"], warm["page_size"])
        candidate.rmsnorm_quant_int8(warm["q_lora"], warm["q_lora_weight"], cases.EPS)
    print("boost prewarm:", ensure_boost(_prewarm, timeout_s=20.0))

    decode_ms = list(cases.DECODE_M)
    verify_ms = [m for m in cases.VERIFY_M if m not in cases.DECODE_M]
    prefill_ms = list(cases.PREFILL_M)
    workloads = []
    for chain in ("kvchain", "qlora"):
        for m in sorted(set(decode_ms) | set(verify_ms) | set(prefill_ms)):
            case = cases.build_case(m)
            weight = 1.0 if (m in decode_ms or m in prefill_ms) else 0.0
            if chain == "kvchain":
                # Deployable split candidate: KV copy + norm/RoPE + store.
                # Outside the measured-good allowlist the deployed path runs.
                base_fn = lambda c=case: deployed.kv_chain(c)
                guarded = candidate.kv_allowed(m)
                if guarded:
                    cand_fn = lambda c=case: candidate.kv_norm_rope_store(
                        c["kv"], c["kv_weight"], cases.EPS,
                        c["cos_sin"], c["positions"],
                        c["swa_cache"], c["swa_loc"], c["page_size"],
                        write_back=False)
                else:
                    cand_fn = base_fn
                launches = {"candidate": 1, "baseline": 3}
            else:
                base_fn = lambda c=case: deployed.qlora_chain(c)
                guarded = candidate.qlora_allowed(m)
                if guarded:
                    cand_fn = lambda c=case: candidate.rmsnorm_quant_int8(
                        c["q_lora"], c["q_lora_weight"], cases.EPS)
                else:
                    cand_fn = base_fn
                launches = {"candidate": 1, "baseline": 2}
            doc = measure_workload(tb, base_fn, cand_fn, launches,
                                   use_graph=GRAPH_MODE)
            doc["name"] = f"{chain}_m{m}"
            doc["weight"] = weight
            doc["valid"] = True
            doc["candidate_used"] = bool(guarded)
            if chain == "qlora":
                q_mode, q_bm, q_warps = candidate.qlora_dispatch(m)
                floor_grid = (m + q_bm - 1) // q_bm
                xq_f = torch.empty_like(case["q_lora"], dtype=torch.int8)
                sc_f = torch.empty((m,), device="cuda", dtype=torch.float32)
                floor_fn = lambda c=case, a=xq_f, b=sc_f, mm=m: candidate.copy_floor_qlora(c["q_lora"], a, b, mm)
            else:
                k_mode, k_bm, k_warps = candidate.kv_dispatch(m)
                floor_grid = (m + k_bm - 1) // k_bm
                floor_fn = lambda c=case, mm=m: candidate.copy_floor_kv(
                    c["kv"], c["swa_cache"], c["swa_loc"], c["page_size"], mm)
            floor_ms = measure_fn_floor(tb, floor_fn, use_graph=GRAPH_MODE)
            noop_ms = measure_launch_floor(tb, floor_grid, q_warps if chain == "qlora" else k_warps,
                                           use_graph=GRAPH_MODE)
            doc["roofline"] = roofline(
                chain, m, doc["median_ms"], doc["baseline_median_ms"],
                write_back=(chain != "kvchain"), floor_ms=floor_ms,
                noop_ms=noop_ms)
            workloads.append(doc)
            print(f"{doc['name']:>14} base={doc['baseline_median_ms']*1e3:9.2f}us "
                  f"cand={doc['median_ms']*1e3:9.2f}us "
                  f"speedup={doc['speedup']:.3f}x AA={doc['aa_measured_pct']:.2f}% "
                  f"burst={doc['burst']} clock={doc['clock_before_mhz']}->{doc['clock_after_mhz']}")

    weighted = [w for w in workloads if w["weight"] > 0]
    denom = sum(w["weight"] for w in weighted)
    weighted_speedup = sum(w["weight"] * w["speedup"] for w in weighted) / denom
    min_speedup = min(w["speedup"] for w in workloads)

    used = [w for w in workloads if w.get("candidate_used")]
    low_util = [w["name"] for w in used
                if w["roofline"]["regime_util_pct"] < 70.0]
    mid_band = [w["name"] for w in used
                if 70.0 <= w["roofline"]["regime_util_pct"] < 85.0]
    mid_band_speedup_fail = [
        n for n in mid_band
        for w in used if w["name"] == n and w["speedup"] < 1.05]
    served = [w for w in workloads if w["weight"] > 0]
    # Shape-guarded deployment (user guidance 15:55): the candidate replaces
    # the deployed kernels only on measured-good shapes; every other shape
    # must run the deployed baseline unchanged (speedup = 1 within A/A). The
    # >=5% operator-level win is therefore required on guarded serving
    # shapes only, while unguarded shapes must not regress.
    guarded_served = [w for w in served if w.get("candidate_used")]
    lost_5pct = [w["name"] for w in guarded_served if w["speedup"] < 1.05]
    unguarded_regression = [
        w["name"] for w in workloads
        if not w.get("candidate_used")
        and w["speedup"] < 1.0 - UNGUARDED_TOL_PCT / 100.0]
    acceptance = {
        "min_util_pct": 70.0,
        "target_util_pct": 85.0,
        "util_70_pass": not low_util,
        "util_85_target": not low_util and not mid_band,
        "below_70": low_util,
        "mid_band_70_85": mid_band,
        "mid_band_speedup_5pct_fail": sorted(set(mid_band_speedup_fail)),
        "serving_shapes_below_5pct_win": lost_5pct,
        "unguarded_regression": unguarded_regression,
        "full_shape_sweep": True,
        "guarded_shapes": sorted(w["name"] for w in used),
        "guarded_serving_shapes": sorted(w["name"] for w in guarded_served),
        "unguarded_shapes": sorted(w["name"] for w in workloads
                                   if not w.get("candidate_used")),
        "shapes_measured": sorted({int(w["name"].rsplit("_m", 1)[1])
                                   for w in workloads}),
        "serving_weighted_speedup": round(
            sum(w["weight"] * w["speedup"] for w in served)
            / sum(w["weight"] for w in served), 4),
        "guarded_serving_weighted_speedup": (
            round(sum(w["weight"] * w["speedup"] for w in guarded_served)
                  / sum(w["weight"] for w in guarded_served), 4)
            if guarded_served else 0.0),
        # Operator-level (kernel-vs-kernel) aggregate over the guarded
        # shapes; this is the >=5% reference, not e2e.
        "operator_speedup_guarded_shapes": (
            round(sum(w["speedup"] for w in used) / len(used), 4)
            if used else 0.0),
        "operator_speedup_all_shapes": round(
            sum(w["speedup"] for w in workloads) / len(workloads), 4),
        "operator_speedup_min_shape": round(
            min(w["speedup"] for w in workloads), 4),
    }
    # Binding rule (operator-level): >=85% regime-util on every guarded
    # shape, OR >=70% on every guarded shape AND >=1.05x kernel-vs-kernel
    # speedup against the deployed operator kernels; at least one shape must
    # be guarded, and unguarded shapes must not regress.
    acceptance["binding_accept"] = bool(
        used and not unguarded_regression
        and (acceptance["util_85_target"]
             or (acceptance["util_70_pass"]
                 and acceptance["operator_speedup_guarded_shapes"] >= 1.05)))

    doc = {
        "run_id": args.run_id,
        "candidate_id": open(f"runs/{args.run_id}/candidate.txt").read().split()[0],
        "unit": "ms",
        "baseline_class": "deployed-service-kernel",
        "comparison": (
            "same process, same buffers, same burst per workload; ABBA "
            "interleaved; deployed kernels vs fused Triton candidate"),
        "tolerance_basis": "n/a (benchmark)",
        "device": {
            "visibility": (vis if vis.startswith(("CUDA_VISIBLE_DEVICES=",
                                                  "MACA_VISIBLE_DEVICES="))
                           else "CUDA_VISIBLE_DEVICES=" + vis),
            "pci_bus_id": pci,
            "name": str(getattr(props, "name", "")),
        },
        "weighted_speedup": weighted_speedup,
        "min_workload_speedup": min_speedup,
        "acceptance": acceptance,
        "workloads": workloads,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=2)
    print(f"weighted_speedup={weighted_speedup:.4f} min={min_speedup:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
