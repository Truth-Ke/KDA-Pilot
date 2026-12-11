#!/usr/bin/env python3
"""Correctness matrix for the fused Q-RoPE + KV norm/RoPE/store candidate.

Compares the candidate against (a) the deployed kernels on identical inputs
and (b) an independent fp32 reference implementing the deployed clauses. The
gate tolerance is derived from bf16 rounding (one rounding at the KV norm
output and one at the rope output), never relaxed to hide a semantic
difference. Writes runs/<run_id>/correctness.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eval import cases, deployed, reference  # noqa: E402
from src import candidate  # noqa: E402

TOLERANCE_BASIS = (
    "deployed DSV4.1 chain math (Q: rope only, q_head_norm=False; KV: fp32 "
    "weighted RMSNorm rounded to bf16 before the GPT-J interleaved 64-dim "
    "RoPE, fp32 rotate then bf16); tolerance is one bf16 rounding unit: "
    "atol=2e-2, rtol=7.8e-3; int8 xq atol=1 LSB"
)
ATOL = 2e-2
RTOL = 7.8125e-3  # 2^-7, one bf16 ulp
XQ_ATOL = 1.0


def _metrics(cand: torch.Tensor, ref: torch.Tensor, atol: float, rtol: float) -> dict:
    cf = cand.float()
    rf = ref.float()
    diff = (cf - rf).abs()
    denom = atol + rtol * rf.abs()
    margin = (diff / denom).max().item() if diff.numel() else 0.0
    finite = torch.isfinite(cf).all().item()
    cos = torch.nn.functional.cosine_similarity(
        cf.flatten(), rf.flatten(), dim=0).item() if cf.numel() else 1.0
    max_abs = diff.max().item() if diff.numel() else 0.0
    max_rel = (diff / rf.abs().clamp_min(1e-30)).max().item() if diff.numel() else 0.0
    rmse = diff.pow(2).mean().sqrt().item() if diff.numel() else 0.0
    return {
        "max_abs": round(max_abs, 8),
        "max_rel": round(max_rel, 8),
        "rmse": round(rmse, 8),
        "cosine": round(cos, 8),
        "normalized_margin": round(margin, 6),
        "non_finite": 0 if finite else int((~torch.isfinite(cf)).sum().item()),
        "pass": bool(finite and margin <= 1.0),
    }


def _int8_metrics(cand: torch.Tensor, ref: torch.Tensor) -> dict:
    diff = (cand.to(torch.int16) - ref.to(torch.int16)).abs()
    mism = (diff > 0).float().mean().item()
    margin = diff.float().max().item() / XQ_ATOL
    return {
        "max_abs": int(diff.max().item()),
        "mismatch_fraction": round(mism, 8),
        "normalized_margin": margin,
        "pass": margin <= 1.0,
    }


def _negatives(case: dict) -> list[dict]:
    """Wrong-math cases; each must exceed the frozen tolerance (margin > 1)."""
    out = []
    ref_q, ref_kv, ref_cache = reference.qk_rope_reference(case)
    cs = case["cos_sin"][case["positions"].long()].float()
    while cs.dim() < case["q"].dim():
        cs = cs.unsqueeze(-2)

    # 1. Q rope with half-split (NeoX) pairs instead of interleaved.
    qf = case["q"].float()
    tail = qf[..., -candidate.ROPE_DIM:]
    a, b = tail[..., :32], tail[..., 32:]
    cos, sin = cs[..., 0::2], cs[..., 1::2]
    wrong_tail = torch.cat([(a * cos - b * sin), (a * sin + b * cos)], dim=-1)
    wrong = case["q"].clone()
    wrong[..., -candidate.ROPE_DIM:] = wrong_tail.to(torch.bfloat16)
    m = _metrics(wrong, ref_q, ATOL, RTOL)
    out.append({"name": "q_rope_half_split_not_interleaved",
                "rejected": m["normalized_margin"] > 1.0,
                "evidence": f"margin={m['normalized_margin']}"})

    # 2. Q not rotated at all.
    m = _metrics(case["q"].clone(), ref_q, ATOL, RTOL)
    out.append({"name": "q_rope_missing",
                "rejected": m["normalized_margin"] > 1.0,
                "evidence": f"margin={m['normalized_margin']}"})

    # 3. KV norm missing (rope on the raw row).
    wrong_kv = reference.rope_interleaved(case["kv"], case["cos_sin"],
                                          case["positions"])
    m = _metrics(wrong_kv, ref_kv, ATOL, RTOL)
    out.append({"name": "kv_norm_missing",
                "rejected": m["normalized_margin"] > 1.0,
                "evidence": f"margin={m['normalized_margin']}"})

    # 4. KV weight dropped.
    wrong_kv = reference.kv_norm_rope(case["kv"], torch.ones_like(case["kv_weight"]),
                                      1e-20, case["cos_sin"], case["positions"])
    m = _metrics(wrong_kv, ref_kv, ATOL, RTOL)
    out.append({"name": "kv_weight_dropped",
                "rejected": m["normalized_margin"] > 1.0,
                "evidence": f"margin={m['normalized_margin']}"})

    # 5. Wrong eps (materially changes the norm scale).
    wrong_kv = reference.kv_norm_rope(case["kv"], case["kv_weight"], 1.0,
                                      case["cos_sin"], case["positions"])
    m = _metrics(wrong_kv, ref_kv, ATOL, RTOL)
    out.append({"name": "kv_wrong_eps_1e0",
                "rejected": m["normalized_margin"] > 1.0,
                "evidence": f"margin={m['normalized_margin']}"})

    # 6. Cache row not written for a positive location.
    idx = [i for i, l in enumerate(case["swa_loc"].tolist()) if l >= 0]
    if idx:
        keep = torch.ones_like(case["swa_loc"])
        keep[idx[0]] = 0
        missing = reference.store_bf16(case["swa_cache"], case["swa_loc"] * keep,
                                       ref_kv, case["page_size"])
        m = _metrics(missing, ref_cache, ATOL, RTOL)
        out.append({"name": "cache_row_missing",
                    "rejected": m["normalized_margin"] > 1.0,
                    "evidence": f"margin={m['normalized_margin']}"})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--candidate", default="src/candidate.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", type=int, default=None)
    args = ap.parse_args()

    torch.cuda.init()
    dev = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    pci = str(getattr(props, "pci_bus_id", "")) or "unknown"
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not vis.startswith("CUDA_VISIBLE_DEVICES="):
        vis = "CUDA_VISIBLE_DEVICES=" + vis

    print("deployed self-check:", json.dumps(deployed.self_check()))
    # Kernel correctness is proven on the full sweep with the dispatch guard
    # bypassed; the guard itself is checked by dedicated invariants below.
    candidate._ALLOWED_M_KV = ""
    candidate._ALLOWED_M_QLORA = ""
    deployed.warmup()

    ms = sorted(set(cases.DECODE_M) | set(cases.VERIFY_M) | set(cases.PREFILL_M))
    case_results = []
    any_fail = False
    for m in ms:
        case = cases.build_case(m, device=dev)
        dep = cases.fresh_case(case)
        q_dep = deployed.q_rope_chain(dep)
        kv_dep = deployed.kv_chain(dep)
        cache_dep = dep["swa_cache"]
        y_dep, xq_dep, scale_dep = deployed.qlora_chain(dep)

        cand = cases.fresh_case(case)
        ok_q = candidate.q_rope(cand["q"], cand["cos_sin"], cand["positions"])
        ok_kv = candidate.kv_norm_rope_store(
            cand["kv"], cand["kv_weight"], cases.EPS,
            cand["cos_sin"], cand["positions"],
            cand["swa_cache"], cand["swa_loc"], cand["page_size"],
            write_back=True)
        ok = bool(ok_q and ok_kv)
        xq_c = torch.empty_like(cand["q_lora"], dtype=torch.int8)
        scale_c = torch.empty((m,), device=dev, dtype=torch.float32)
        res = candidate.rmsnorm_quant_int8(
            cand["q_lora"], cand["q_lora_weight"], cases.EPS, xq_c, scale_c)

        # The fp32 reference uses a Python paged-store loop; keep it to the
        # decode/verify range and gate prefill shapes on deployed comparison.
        do_ref = m <= 4096
        if do_ref:
            ref_q, ref_kv, ref_cache = reference.qk_rope_reference(case)
            ref_y, ref_xq, ref_scale = reference.qlora_reference(case)

        parts = {}
        if not ok:
            parts["guard"] = {"pass": False, "evidence": "candidate guard refused"}
        else:
            parts["q_vs_deployed"] = _metrics(cand["q"], q_dep, ATOL, RTOL)
            parts["kv_vs_deployed"] = _metrics(cand["kv"], kv_dep, ATOL, RTOL)
            parts["cache_vs_deployed"] = _metrics(cand["swa_cache"], cache_dep, ATOL, RTOL)
            if do_ref:
                parts["q_vs_fp32"] = _metrics(cand["q"], ref_q, ATOL, RTOL)
                parts["kv_vs_fp32"] = _metrics(cand["kv"], ref_kv, ATOL, RTOL)
                parts["cache_vs_fp32"] = _metrics(cand["swa_cache"], ref_cache, ATOL, RTOL)
                parts["baseline_golden_q"] = _metrics(q_dep, ref_q, ATOL, RTOL)
                parts["baseline_golden_kv"] = _metrics(kv_dep, ref_kv, ATOL, RTOL)
            # Deployable arm at the pool call site: no in-place kv write.
            nowb = cases.fresh_case(case)
            kv_before = nowb["kv"].clone()
            candidate.kv_norm_rope_store(
                nowb["kv"], nowb["kv_weight"], cases.EPS,
                nowb["cos_sin"], nowb["positions"],
                nowb["swa_cache"], nowb["swa_loc"], nowb["page_size"],
                write_back=False)
            parts["cache_vs_deployed_nowb"] = _metrics(
                nowb["swa_cache"], cache_dep, ATOL, RTOL)
            parts["kv_unchanged_nowb"] = {
                "pass": bool(torch.equal(nowb["kv"], kv_before)),
                "normalized_margin": 0.0 if torch.equal(nowb["kv"], kv_before) else 1e9,
            }
        if res is not None:
            parts["xq_vs_deployed"] = _int8_metrics(xq_c, xq_dep)
            if do_ref:
                parts["xq_vs_fp32"] = _int8_metrics(xq_c, ref_xq)
            parts["scale_vs_deployed"] = _metrics(
                scale_c.reshape(-1), scale_dep.reshape(-1), 0.0, 1e-5)
        passed = all(p.get("pass", False) for p in parts.values())
        any_fail = any_fail or not passed
        case_results.append({"name": f"m{m}", "m": m, "pass": passed, "parts": parts})
        print(f"m={m:>3d} pass={passed} "
              f"q_margin={parts.get('q_vs_deployed', {}).get('normalized_margin')} "
              f"kv_margin={parts.get('kv_vs_deployed', {}).get('normalized_margin')} "
              f"cache_margin={parts.get('cache_vs_deployed', {}).get('normalized_margin')}")

    main_case = cases.build_case(15, device=dev)
    neg = _negatives(main_case) if os.environ.get("QK_SKIP_NEGATIVES") != "1" else []
    negatives_pass = all(n["rejected"] for n in neg) if neg else True

    inv = []
    inv_case = cases.build_case(15, device=dev)
    qlora_before = inv_case["q_lora"].clone()
    cos_before = inv_case["cos_sin"].clone()
    candidate.q_rope(inv_case["q"], inv_case["cos_sin"], inv_case["positions"])
    kv_in_before = inv_case["kv"].clone()
    candidate.kv_norm_rope_store(
        inv_case["kv"], inv_case["kv_weight"], cases.EPS,
        inv_case["cos_sin"], inv_case["positions"],
        inv_case["swa_cache"], inv_case["swa_loc"], inv_case["page_size"],
        write_back=False)
    inv.append({"name": "q_lora_unchanged",
                "pass": bool(torch.equal(inv_case["q_lora"], qlora_before))})
    inv.append({"name": "cos_sin_unchanged",
                "pass": bool(torch.equal(inv_case["cos_sin"], cos_before))})
    inv.append({"name": "kv_unchanged_write_back_off",
                "pass": bool(torch.equal(inv_case["kv"], kv_in_before))})

    a = cases.build_case(15, device=dev)
    b = cases.build_case(15, device=dev)
    for c in (a, b):
        candidate.q_rope(c["q"], c["cos_sin"], c["positions"])
        candidate.kv_norm_rope_store(
            c["kv"], c["kv_weight"], cases.EPS, c["cos_sin"],
            c["positions"], c["swa_cache"], c["swa_loc"], c["page_size"],
            write_back=False)
    inv.append({"name": "repeat_calls_bit_equal",
                "pass": bool(torch.equal(a["q"], b["q"])
                             and torch.equal(a["kv"], b["kv"])
                             and torch.equal(a["swa_cache"], b["swa_cache"]))})

    # Guard: an out-of-matrix shape must be refused (caller falls back).
    g = cases.build_case(8, device=dev)
    wrong_heads = g["q"].reshape(8, 4, 2 * candidate.HEAD_DIM)[:, :, :candidate.HEAD_DIM]
    guard_ok = not candidate.q_rope(wrong_heads, g["cos_sin"], g["positions"])
    inv.append({"name": "guard_refuses_non_matrix_shape", "pass": bool(guard_ok)})

    # Explicit shape-guarded dispatch invariants.
    candidate._ALLOWED_M_KV = "8,16"
    candidate._ALLOWED_M_QLORA = "none"
    inv.append({"name": "allowlist_allows_measured_good",
                "pass": bool(candidate.kv_allowed(8) and candidate.kv_allowed(16))})
    inv.append({"name": "allowlist_refuses_outside",
                "pass": bool(not candidate.kv_allowed(15) and not candidate.kv_allowed(16384))})
    inv.append({"name": "qlora_disable_sentinel",
                "pass": bool(not candidate.qlora_allowed(15))})
    candidate._ALLOWED_M_KV = ""
    candidate._ALLOWED_M_QLORA = ""

    invariants_pass = all(i["pass"] for i in inv)
    doc = {
        "run_id": args.run_id,
        "candidate_id": open(f"runs/{args.run_id}/candidate.txt").read().split()[0],
        "tolerance_basis": TOLERANCE_BASIS,
        "atol": ATOL,
        "rtol": RTOL,
        "xq_atol": XQ_ATOL,
        "pass": bool(not any_fail and negatives_pass and invariants_pass),
        "baseline_golden_pass": all(
            case["parts"].get("baseline_golden_q", {"pass": True}).get("pass", True)
            and case["parts"].get("baseline_golden_kv", {"pass": True}).get("pass", True)
            for case in case_results if case["m"] <= 4096),
        "cases": case_results,
        "negatives": neg,
        "invariants": inv,
        "device": {"visibility": vis, "pci_bus_id": pci,
                   "name": str(getattr(props, "name", ""))},
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=2)
    print("CORRECTNESS", "PASS" if doc["pass"] else "FAIL",
          "negatives", negatives_pass, "invariants", invariants_pass,
          "baseline_golden", doc["baseline_golden_pass"])
    return 0 if doc["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
