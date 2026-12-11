#!/usr/bin/env python3
"""Smoke test: freshly built mcFlashMLA (pinned repo 82c9f1b, hdim 576/512)."""
import json, os, sys, time
import torch

def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else "runs/mctlass_smoke/smoke.json"
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    import flash_mla_cuda
    res = {"module": flash_mla_cuda.__file__,
           "torch": torch.__version__, "cuda": torch.version.cuda,
           "device": torch.cuda.get_device_name(0)}
    print("module", res["module"])
    torch.manual_seed(0)
    dev = "cuda"
    b, hq, dv, topk, page, blocks = 1, 64, 512, 640, 256, 8
    res["cases"] = {}
    for d in (576, 512):
        q = (torch.randn(b, 1, hq, d, device=dev, dtype=torch.bfloat16) * 0.1)
        kv = (torch.randn(blocks * page, d, device=dev, dtype=torch.bfloat16) * 0.1)
        cache = kv.view(blocks, page, 1, d)
        idx = torch.randperm(blocks * page, device=dev)[:topk].to(torch.int32).view(b, 1, topk)
        lens = torch.full((b,), topk, dtype=torch.int32, device=dev)
        bt = torch.zeros(b, blocks, dtype=torch.int32, device=dev)
        valid = torch.zeros((b, 1, 1), dtype=torch.bool, device=dev)
        scale = d ** -0.5
        meta, ns = flash_mla_cuda.get_mla_metadata(lens, hq, 1, hq, False, topk)
        torch.cuda.synchronize()
        out, lse = flash_mla_cuda.fwd_kvcache_mla(
            q, cache, None, dv, lens, bt, scale, False, meta, ns, False,
            idx, valid, 1, 0, None)
        torch.cuda.synchronize()
        k_sel = kv[idx[0, 0]].float()
        v_sel = k_sel[:, :dv]
        logits = (q[0, 0].float() @ k_sel.T) * scale
        p = torch.softmax(logits, dim=-1)
        ref = p @ v_sel
        diff = (out[0, 0, :, :dv].float() - ref).abs()
        c = {"d_qk": d, "out_shape": list(out.shape), "lse_shape": list(lse.shape),
             "max_abs": float(diff.max()), "mean_abs": float(diff.mean())}
        print(f"d={d}: max_abs {c['max_abs']:.3e} mean_abs {c['mean_abs']:.3e}")
        for _ in range(3):
            flash_mla_cuda.fwd_kvcache_mla(q, cache, None, dv, lens, bt, scale, False,
                                      meta, ns, False, idx, valid, 1, 0, None)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        n = 20
        for _ in range(n):
            flash_mla_cuda.fwd_kvcache_mla(q, cache, None, dv, lens, bt, scale, False,
                                      meta, ns, False, idx, valid, 1, 0, None)
        torch.cuda.synchronize()
        c["us_per_call"] = (time.perf_counter() - t0) / n * 1e6
        print(f"d={d}: us_per_call {c['us_per_call']:.2f}")
        res["cases"][d] = c
    json.dump(res, open(out_path, "w"), indent=2)
    print("wrote", out_path)

if __name__ == "__main__":
    main()
