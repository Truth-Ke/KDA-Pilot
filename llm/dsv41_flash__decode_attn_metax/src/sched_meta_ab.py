#!/usr/bin/env python3
"""C2 evaluation: FlashMLA split-KV scheduler-metadata variants on C550.

Runs only in a coordinator-announced stop window on GPU5 / taskset 160-175.
Compares, in one process and with CUDA-graph replay at serving shapes:

  baseline      deployed path: empty FlashMLASchedMeta, the extension's own
                <<<1,32>>> scheduler kernel runs once per graph (production
                pattern: one schedule per compress ratio per step)
  serial-reuse  precomputed metadata = the extension's own schedule, reused
                (scheduler kernel removed; bit-exact control)
  jit-serial    SGLang JIT flashmla_sched_meta(schedule="serial")
  jit-parallel  SGLang JIT flashmla_sched_meta(schedule="parallel")
  jit-windowed  SGLang JIT flashmla_sched_meta(schedule="windowed")

Every number is measured here; nothing is assumed. If a variant cannot be
constructed (e.g. the JIT kernel fails to compile on MACA) it is recorded as
unavailable with the error, not fabricated.
"""

import argparse
import json
import math
import os
import statistics
import sys
import time

import torch

# C550 roofline constants (user-provided, C550-PL):
PEAK_BF16_TFLOPS = 280.0
PEAK_INT8_TOPS = 560.0
HBM_ACH_GBS = 1558.0   # measured achievable read-only
HBM_NOM_GBS = 1600.0   # nominal range 1600-1800 GB/s, lower end


def log(msg):
    print(f"[sched_meta_ab] {msg}", flush=True)


def roofline_model(m_tokens, n_requests, topk_width, extra, h_q=64, d=512,
                   block_n=64, real_heads=8):
    """Roofline for the FlashMLA sparse decode kernel work per attention call.

    Compute: QK^T + PV = 4 * M * h_q * topk_eff * d FLOP (2 matmuls, 2 flops
    per MAC). h_q is the padded 64 on TP8.
    Memory, query-major (upper bound on DRAM traffic): every query token reads
    its own topk KV row.
    Memory, per-request (lower bound, verify tokens of one request share the
    same context and therefore L2-serve most of the KV): unique KV once per
    request.
    """
    topk_eff = math.ceil(topk_width / block_n) * block_n + extra
    flops = 4.0 * m_tokens * h_q * topk_eff * d
    kv_query_major = m_tokens * topk_eff * d * 2
    kv_per_request = n_requests * topk_eff * d * 2
    q_out = 2 * m_tokens * h_q * d * 2
    t_compute = flops / (PEAK_BF16_TFLOPS * 1e12) * 1e6
    t_qm_ach = (kv_query_major + q_out) / (HBM_ACH_GBS * 1e9) * 1e6
    t_qm_nom = (kv_query_major + q_out) / (HBM_NOM_GBS * 1e9) * 1e6
    t_req_ach = (kv_per_request + q_out) / (HBM_ACH_GBS * 1e9) * 1e6
    t_req_nom = (kv_per_request + q_out) / (HBM_NOM_GBS * 1e9) * 1e6
    real_flops = flops * real_heads / h_q
    real_q_out = 2 * m_tokens * real_heads * d * 2
    t_real_compute = real_flops / (PEAK_BF16_TFLOPS * 1e12) * 1e6
    t_real_req_ach = (kv_per_request + real_q_out) / (HBM_ACH_GBS * 1e9) * 1e6
    return {
        "m_tokens": m_tokens, "n_requests": n_requests,
        "topk_eff": topk_eff, "h_q_padded": h_q, "d": d,
        "flops_gflop": flops / 1e9,
        "kv_query_major_mb": kv_query_major / 1e6,
        "kv_per_request_mb": kv_per_request / 1e6,
        "compute_us_at_280tflops": t_compute,
        "mem_us_query_major_ach1558": t_qm_ach,
        "mem_us_query_major_nom1600": t_qm_nom,
        "mem_us_per_request_ach1558": t_req_ach,
        "mem_us_per_request_nom1600": t_req_nom,
        "roofline_us_query_major": max(t_compute, t_qm_ach),
        "roofline_bound_query_major": "compute" if t_compute >= t_qm_ach else "memory",
        "roofline_us_per_request": max(t_compute, t_req_ach),
        "roofline_bound_per_request": "compute" if t_compute >= t_req_ach else "memory",
        "real_heads": real_heads,
        "real_heads_compute_us": t_real_compute,
        "real_heads_roofline_us_per_request": max(t_real_compute, t_real_req_ach),
        "int8_peak_tops": PEAK_INT8_TOPS,
        "int8_note": "not applicable: deployed KV cache is bf16",
    }


def classify(roofline_query_major_us, roofline_per_request_us, compute_us,
             mem_query_major_us, measured_us, launch_floor_us):
    if launch_floor_us and max(roofline_query_major_us,
                               roofline_per_request_us) <= launch_floor_us:
        regime = "launch-bound"
    elif mem_query_major_us >= compute_us:
        regime = "bandwidth-bound"
    else:
        regime = "compute-bound"
    ref = launch_floor_us if regime == "launch-bound" else roofline_query_major_us
    return {
        "regime": regime,
        "reference_us": ref,
        "measured_us": measured_us,
        "achieved_vs_reference_pct": (100.0 * ref / measured_us
                                      if measured_us and ref else None),
        "launch_floor_us": launch_floor_us,
        "roofline_query_major_us": roofline_query_major_us,
        "roofline_per_request_us": roofline_per_request_us,
        "launch_bound": regime == "launch-bound",
    }


def measure_launch_floor(replays=200, small_burst=40):
    """Measured minimal real launch cost on this device (same event/wall
    method as the kernel blocks). A launch floor is the right reference for
    launch/latency-bound decode shapes."""
    import triton
    import triton.language as tl

    @triton.jit
    def _tiny(out):
        tl.store(out + tl.program_id(0), 0)

    out = torch.zeros(64, dtype=torch.int32, device="cuda")
    _tiny[(1,)](out)  # JIT compile + warm
    torch.cuda.synchronize()

    def burst(n):
        t0 = time.perf_counter()
        for _ in range(n):
            _tiny[(1,)](out)
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / n * 1e6

    _ = burst(10)
    wall = burst(replays)
    small = burst(small_burst)
    return {"tool": "triton tiny kernel, grid (1,), 1 program",
            "wall_us_per_launch_burst%d" % replays: wall,
            "wall_us_per_launch_burst%d" % small_burst: small,
            "note": "host submit included; use the burst %d value as the "
                    "per-step amortized floor" % small_burst}


def build_case(m_tokens, swa=128, extra=512, page=256, num_pages=1024,
               seed=0, device="cuda:0", n_requests=None, layout="random"):
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    q = torch.randn(m_tokens, 1, 64, 512, generator=g, device=device,
                    dtype=torch.bfloat16)
    k = torch.randn(num_pages, page, 1, 512, generator=g, device=device,
                    dtype=torch.bfloat16) * 0.1
    n_req = n_requests or m_tokens
    span = num_pages * page
    if layout == "contiguous":
        # Production-like: each request reads a contiguous token window, and
        # verify/draft tokens of one request share those pages (L2 reuse).
        pages_per_req = 8
        idx = torch.empty((m_tokens, 1, swa), device=device, dtype=torch.int32)
        xi = (torch.empty((m_tokens, 1, extra), device=device,
                          dtype=torch.int32) if extra else None)
        for t in range(m_tokens):
            r = t * n_req // m_tokens
            base = (r * pages_per_req) % max(num_pages - pages_per_req, 1)
            window = torch.arange(base * page, base * page + swa,
                                  device=device, dtype=torch.int32)
            idx[t, 0] = window
            if extra:
                ew = torch.arange(base * page, base * page + extra,
                                  device=device, dtype=torch.int32)
                xi[t, 0] = ew
    else:
        idx = torch.randint(0, span, (m_tokens, 1, swa), generator=g,
                            device=device, dtype=torch.int32)
        xi = (torch.randint(0, span, (m_tokens, 1, extra), generator=g,
                            device=device, dtype=torch.int32) if extra else None)
    topk_len = torch.full((m_tokens,), swa, device=device, dtype=torch.int32)
    sink = torch.zeros(64, device=device, dtype=torch.float32)
    xk = None
    xtl = None
    if extra:
        xk = torch.randn(num_pages, page, 1, 512, generator=g, device=device,
                         dtype=torch.bfloat16) * 0.1
        xtl = torch.full((m_tokens,), extra, device=device, dtype=torch.int32)
    return dict(q=q, k=k, idx=idx, topk_len=topk_len, sink=sink,
                xk=xk, xi=xi, xtl=xtl, m=m_tokens, swa=swa, extra=extra,
                n_requests=n_req, layout=layout)


def call_attention(case, meta):
    from flash_mla import flash_mla_with_kvcache
    return flash_mla_with_kvcache(
        q=case["q"], k_cache=case["k"], block_table=None, cache_seqlens=None,
        head_dim_v=512, tile_scheduler_metadata=meta,
        softmax_scale=512 ** -0.5, is_fp8_kvcache=False,
        indices=case["idx"], topk_length=case["topk_len"],
        attn_sink=case["sink"], extra_k_cache=case["xk"],
        extra_indices_in_kvcache=case["xi"],
        extra_topk_length=case["xtl"],
    )[0]


def new_meta():
    from flash_mla.flash_mla_interface import FlashMLASchedMeta
    return FlashMLASchedMeta()


def capture_baseline(case, k_calls):
    """Capture one production-like step: one empty metadata object per step,
    so the extension's scheduler kernel is recorded once and the remaining
    calls reuse its output. Returns (graph, meta) and the caller must keep
    `meta` alive: the captured kernels read the metadata tensors it owns."""
    call_attention(case, new_meta())  # eager warm-up: lazy init outside capture
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        meta = new_meta()
        for _ in range(k_calls):
            call_attention(case, meta)
    return g, meta


def capture_precomputed(case, meta, ns, k_calls):
    """Capture one step with caller-provided scheduler metadata: a fresh
    wrapper object per call so every call passes the tensors and the
    extension never runs its own scheduler kernel."""
    g = torch.cuda.CUDAGraph()
    call_attention(case, make_precomputed_meta(meta, ns))  # eager warm-up
    torch.cuda.synchronize()
    with torch.cuda.graph(g):
        for _ in range(k_calls):
            call_attention(case, make_precomputed_meta(meta, ns))
    return g


def time_graph(g, replays):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(replays):
        g.replay()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / replays


def jit_schedule(case, schedule, num_sm_parts, block_size_n=64,
                 fixed_overhead=5):
    from sglang.kernels.ops.attention.dsv4.flashmla_sched_meta import (
        META_INTS, flashmla_sched_meta)
    m = case["m"]
    meta = torch.empty((num_sm_parts, META_INTS), dtype=torch.int32,
                       device=case["q"].device)
    ns = torch.empty((m + 1,), dtype=torch.int32, device=case["q"].device)
    flashmla_sched_meta(
        meta, ns,
        topk_length=case["topk_len"],
        extra_topk_length=case["xtl"],
        block_size_n=block_size_n,
        fixed_overhead_num_blocks=fixed_overhead,
        topk=case["swa"], extra_topk=case["extra"],
        schedule=schedule,
    )
    return meta, ns


def make_precomputed_meta(meta, ns):
    """A real FlashMLASchedMeta carrying caller-provided scheduler metadata.
    A fresh object is created per call so every call passes the tensors and
    the Python wrapper's first-call configuration branch runs with them."""
    from flash_mla.flash_mla_interface import FlashMLASchedMeta
    m = FlashMLASchedMeta()
    m.tile_scheduler_metadata = meta
    m.num_splits = ns
    return m


def eager_output(case, meta_factory):
    out = call_attention(case, meta_factory())
    torch.cuda.synchronize()
    return out


def compare(a, b):
    d = (a.float() - b.float()).abs()
    denom = b.float().abs().clamp_min(1e-6)
    return {
        "bitwise_equal": bool(torch.equal(a, b)),
        "max_abs": float(d.max().item()),
        "max_rel": float((d / denom).max().item()),
        "mean_abs": float(d.mean().item()),
        "non_finite": int((~torch.isfinite(a)).sum().item()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all",
                    choices=["meta", "bench", "sweep", "all"])
    ap.add_argument("--k", type=int, default=40, help="attention calls per step")
    ap.add_argument("--replays", type=int, default=20)
    ap.add_argument("--groups", type=int, default=6)
    ap.add_argument("--sweep-groups", type=int, default=3)
    ap.add_argument("--out", default="runs/window/sched_meta.json")
    ap.add_argument("--tag", default="window")
    ap.add_argument("--page", type=int, default=256,
                    help="k_cache page_block_size (deployed SWA pool page size)")
    ap.add_argument("--layout", choices=["random", "contiguous"],
                    default="random",
                    help="KV index layout: random pages (worst case) or "
                         "production-like contiguous per-request windows")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    t_start = time.time()
    res = {"tag": args.tag, "stage": args.stage, "k_calls": args.k,
           "replays": args.replays, "groups": args.groups,
           "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
           "acceptance": {
               "min_regime_utilization_pct": 70.0,
               "target_regime_utilization_pct": 85.0,
               "operator_level_min_speedup_vs_deployed": 1.05,
               "goal": "util_pct >= 85 OR (util_pct >= 70 AND "
                       "operator_speedup_vs_deployed >= 1.05)",
               "floor": "any candidate below 70% utilization must keep "
                        "being optimized; the task is not closed there",
               "speedup_kind": "operator-level (kernel-vs-kernel) at the same "
                               "serving shapes, in-process A/B vs the deployed "
                               "baseline operator; e2e is Gate 3, not this rule",
               "note": "regime reference = roofline (compute/BW) or measured "
                       "launch floor for launch-bound shapes; util_pct and "
                       "operator_speedup_vs_deployed are recorded per variant "
                       "round and per Gate-2 shape",
           }}

    props = torch.cuda.get_device_properties(0)
    res["device"] = {
        "name": props.name,
        "multi_processor_count": props.multi_processor_count,
        "visibility": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "total_mem_gb": props.total_memory / (1 << 30),
    }
    log(f"device {props.name} sm={props.multi_processor_count} "
        f"vis={os.environ.get('CUDA_VISIBLE_DEVICES')}")
    try:
        res["launch_floor"] = measure_launch_floor()
        log(f"launch floor: {res['launch_floor']}")
    except Exception as e:  # noqa: BLE001
        res["launch_floor"] = {"unavailable": repr(e)}
        log(f"launch floor UNAVAILABLE: {e!r}")

    case = build_case(60, page=args.page, n_requests=15,
                      layout=args.layout)  # verify bs=15 -> M=60
    res["case"] = {k: v for k, v in case.items() if not torch.is_tensor(v)}
    res["roofline_m60"] = roofline_model(60, 15, case["swa"], case["extra"] or 0)
    log(f"roofline(M=60): {json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in res['roofline_m60'].items()})[:400]}")

    # --- baseline eager call: capture the extension's own schedule ----------
    try:
        base_meta = new_meta()
        base_out = call_attention(case, base_meta)
        torch.cuda.synchronize()
        ext_meta = base_meta.tile_scheduler_metadata
        ext_ns = base_meta.num_splits
        res["baseline_meta"] = {
            "meta_shape": list(ext_meta.shape), "meta_dtype": str(ext_meta.dtype),
            "num_splits_shape": list(ext_ns.shape),
            "num_splits": [int(x) for x in ext_ns.tolist()][:64],
            "num_sm_parts": int(ext_meta.shape[0]),
        }
        log(f"baseline metadata {tuple(ext_meta.shape)} num_splits "
            f"{ext_ns.tolist()[:20]}")
    except Exception as e:  # noqa: BLE001
        res["baseline_error"] = repr(e)
        log(f"BASELINE FAILED: {e!r}")
        json.dump(res, open(args.out, "w"), indent=2)
        return 2

    # --- metadata variants --------------------------------------------------
    variants = {}
    variants["serial-reuse"] = (ext_meta.clone(), ext_ns.clone(),
                                "extension's own schedule, reused")
    num_parts = int(ext_meta.shape[0])
    variant_specs = (
        ("jit-serial", "serial", 5),
        ("jit-parallel", "parallel", 5),
        ("jit-windowed", "windowed", 5),
        ("jit-serial-oh0", "serial", 0),
        ("jit-windowed-oh0", "windowed", 0),
    )
    for name, sched, overhead in variant_specs:
        try:
            t0 = time.time()
            m, ns = jit_schedule(case, sched, num_parts,
                                 fixed_overhead=overhead)
            torch.cuda.synchronize()
            eq_m = bool(torch.equal(m, ext_meta))
            eq_ns = bool(torch.equal(ns, ext_ns))
            variants[name] = (m, ns, f"JIT schedule={sched} overhead={overhead}")
            res.setdefault("variant_meta", {})[name] = {
                "schedule": sched,
                "fixed_overhead_num_blocks": overhead,
                "compile_seconds": round(time.time() - t0, 2),
                "meta_bitwise_equal": eq_m,
                "num_splits_bitwise_equal": eq_ns,
                "num_splits": [int(x) for x in ns.tolist()][:64],
                "num_splits_total": int(ns[-1].item()),
                "num_splits_per_token_hist": (
                    torch.bincount(ns[1:] - ns[:-1]).tolist()),
            }
            log(f"{name}: meta_equal={eq_m} ns_equal={eq_ns} "
                f"splits_total={int(ns[-1].item())}")
        except Exception as e:  # noqa: BLE001
            res.setdefault("variant_meta", {})[name] = {"unavailable": repr(e)}
            log(f"{name} UNAVAILABLE: {e!r}")

    # correctness of each variant vs baseline output (eager)
    res["correctness"] = {}
    for name, (m, ns, _why) in variants.items():
        try:
            out = eager_output(case, lambda m=m, ns=ns: make_precomputed_meta(m, ns))
            res["correctness"][name] = compare(out, base_out)
            log(f"{name} correctness: {res['correctness'][name]}")
        except Exception as e:  # noqa: BLE001
            res["correctness"][name] = {"error": repr(e)}
            log(f"{name} correctness ERROR: {e!r}")

    if args.stage not in ("bench", "sweep", "all"):
        json.dump(res, open(args.out, "w"), indent=2)
        log(f"wrote {args.out}")
        return 0

    # --- graph bench at the verify bucket bs=15 (M=60) ----------------------
    graphs = {}
    keep_alive = []
    try:
        graphs["baseline"], base_meta_ref = capture_baseline(case, args.k)
        keep_alive.append(base_meta_ref)
        log("baseline graph captured")
        for name, (m, ns, _why) in variants.items():
            try:
                graphs[name] = capture_precomputed(case, m, ns, args.k)
                log(f"{name} graph captured")
            except Exception as e:  # noqa: BLE001
                res.setdefault("graph_errors", {})[name] = repr(e)
                log(f"{name} graph FAILED: {e!r}")
    except Exception as e:  # noqa: BLE001
        res["graph_error"] = repr(e)
        log(f"baseline graph FAILED: {e!r}")
        json.dump(res, open(args.out, "w"), indent=2)
        return 3

    # warm every graph
    for g in graphs.values():
        for _ in range(3):
            g.replay()
    torch.cuda.synchronize()

    def block(g):
        return time_graph(g, args.replays) / args.k * 1e6  # us per attention call

    order = [n for n in graphs if n != "baseline"]
    bench = {}
    for name in order:
        gb, gv = graphs["baseline"], graphs[name]
        base_t, var_t, aa_base, aa_var = [], [], [], []
        for _ in range(args.groups):
            b1 = block(gb); v1 = block(gv)
            v2 = block(gv); b2 = block(gb)  # ABBA
            base_t += [b1, b2]; var_t += [v1, v2]
            aa_base.append(abs(b1 - b2) / ((b1 + b2) / 2) * 100)
            aa_var.append(abs(v1 - v2) / ((v1 + v2) / 2) * 100)
        mb, mv = statistics.median(base_t), statistics.median(var_t)
        bench[name] = {
            "baseline_us_per_call": mb,
            "variant_us_per_call": mv,
            "speedup": mb / mv,
            "aa_baseline_pct": statistics.median(aa_base),
            "aa_variant_pct": statistics.median(aa_var),
            "baseline_min_us": min(base_t), "baseline_max_us": max(base_t),
            "variant_min_us": min(var_t), "variant_max_us": max(var_t),
        }
        rl = res["roofline_m60"]
        lf = (res["launch_floor"].get("wall_us_per_launch_burst40")
              if isinstance(res["launch_floor"], dict) else None)
        bench[name]["roofline"] = classify(
            rl["roofline_us_query_major"], rl["roofline_us_per_request"],
            rl["compute_us_at_280tflops"], rl["mem_us_query_major_ach1558"],
            mv, lf)
        util = bench[name]["roofline"]["achieved_vs_reference_pct"]
        bench[name]["utilization_pct"] = util
        bench[name]["speedup_vs_baseline"] = bench[name]["speedup"]
        bench[name]["meets_acceptance"] = bool(
            util is not None and (util >= 85.0 or
                                  (util >= 70.0 and mb / mv >= 1.05)))
        log(f"bench {name}: {mb:.2f} -> {mv:.2f} us/call "
            f"speedup={mb / mv:.4f} AA={bench[name]['aa_baseline_pct']:.2f}%")
    res["bench_m60"] = bench

    # --- Gate 2 sweep over graph buckets and verify shapes ------------------
    if args.stage in ("sweep", "all"):
        best = max(bench, key=lambda n: bench[n]["speedup"]) if bench else None
        res["sweep_best_variant"] = best
        sweep = {}
        if best is None:
            res["sweep_note"] = "no variant graph was available; sweep skipped"
            log("no variant graph available; sweep skipped")
        else:
            log(f"sweep with best variant: {best}")
        shapes = [("decode", b) for b in (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 15)]
        shapes += [("draft", 3 * b) for b in (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 15)]
        shapes += [("verify", 4 * b) for b in (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 15)]
        for kind, m in shapes:
            if best is None:
                break
            key = f"{kind}_m{m}"
            try:
                n_req = (m if kind == "decode"
                         else max(m // 4, 1) if kind == "verify"
                         else max(m // 3, 1))
                c = build_case(m, page=args.page, n_requests=n_req,
                               layout=args.layout)
                gb, gb_meta = capture_baseline(c, args.k)
                keep_alive.append(gb_meta)
                # metadata is shape-dependent: regenerate for this shape
                bm = new_meta(); call_attention(c, bm); torch.cuda.synchronize()
                if best == "serial-reuse":
                    vm, vns = bm.tile_scheduler_metadata.clone(), bm.num_splits.clone()
                else:
                    sched, overhead = {
                        "jit-serial": ("serial", 5),
                        "jit-parallel": ("parallel", 5),
                        "jit-windowed": ("windowed", 5),
                        "jit-serial-oh0": ("serial", 0),
                        "jit-windowed-oh0": ("windowed", 0),
                    }[best]
                    vm, vns = jit_schedule(
                        c, sched, int(bm.tile_scheduler_metadata.shape[0]),
                        fixed_overhead=overhead)
                gv = capture_precomputed(c, vm, vns, args.k)
                for g in (gb, gv):
                    for _ in range(2):
                        g.replay()
                torch.cuda.synchronize()
                bt, vt, aa = [], [], []
                for _ in range(args.sweep_groups):
                    b1 = block(gb); v1 = block(gv); v2 = block(gv); b2 = block(gb)
                    bt += [b1, b2]; vt += [v1, v2]
                    aa.append(abs(b1 - b2) / ((b1 + b2) / 2) * 100)
                mb, mv = statistics.median(bt), statistics.median(vt)
                rl_shape = roofline_model(m, n_req, c["swa"], c["extra"] or 0)
                lf_shape = (res["launch_floor"].get("wall_us_per_launch_burst40")
                            if isinstance(res["launch_floor"], dict) else None)
                sweep[key] = {"baseline_us": mb, "variant_us": mv,
                              "speedup": mb / mv,
                              "aa_pct": statistics.median(aa),
                              "m_tokens": m, "n_requests": n_req,
                              "roofline": classify(
                                  rl_shape["roofline_us_query_major"],
                                  rl_shape["roofline_us_per_request"],
                                  rl_shape["compute_us_at_280tflops"],
                                  rl_shape["mem_us_query_major_ach1558"],
                                  mv, lf_shape)}
                util = sweep[key]["roofline"]["achieved_vs_reference_pct"]
                sweep[key]["utilization_pct"] = util
                sweep[key]["speedup_vs_baseline"] = sweep[key]["speedup"]
                sweep[key]["meets_acceptance"] = bool(
                    util is not None and (util >= 85.0 or
                                          (util >= 70.0 and mb / mv >= 1.05)))
                log(f"sweep {key}: {mb:.2f} -> {mv:.2f} us "
                    f"speedup={mb / mv:.4f} AA={sweep[key]['aa_pct']:.2f}%")
                del c, gb, gv
                torch.cuda.empty_cache()
            except Exception as e:  # noqa: BLE001
                sweep[key] = {"error": repr(e)}
                log(f"sweep {key} ERROR: {e!r}")
                torch.cuda.empty_cache()
        res["sweep"] = sweep

    res["elapsed_seconds"] = round(time.time() - t_start, 1)
    json.dump(res, open(args.out, "w"), indent=2)
    log(f"wrote {args.out} ({res['elapsed_seconds']}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
