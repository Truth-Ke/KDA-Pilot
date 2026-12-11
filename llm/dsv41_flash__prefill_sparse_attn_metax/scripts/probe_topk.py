"""Which topk does the deployed sparse-prefill kernel run?

Timing sweep at the two EXTEND shapes with topk 512 (V4-Flash config default)
and 640 (probe contract), comparing device time with the production trace
launch medians (176.1 us at toks=176; 2097.7 us at toks=2539).
"""
import torch

import flash_mla

torch.set_grad_enabled(False)
H_Q, D_QK, D_V, S_KV = 64, 512, 512, 8192


def build(s_q, topk, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    q = torch.randn((s_q, H_Q, D_QK), generator=g).bfloat16().cuda().contiguous()
    kv = torch.randn((S_KV, 1, D_QK), generator=g).bfloat16().cuda().contiguous()
    idx = torch.randint(0, S_KV, (s_q, 1, topk), generator=g, dtype=torch.int32).cuda().contiguous()
    lens = torch.full((s_q,), topk, dtype=torch.int32).cuda()
    return q, kv, idx, lens


def call(q, kv, idx, lens):
    return flash_mla.flash_mla_sparse_fwd(
        q, kv, idx, sm_scale=1.0 / (D_QK ** 0.5), d_v=D_V, topk_length=lens)[0]


def device_us(fn, iters=4):
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as p:
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
    tot = sum(ev.device_time_total for ev in p.key_averages()
              if "sparse_attn_global_fwd" in ev.key)
    return tot / iters


def main():
    print("flash_mla", getattr(flash_mla, "__version__", "?"))
    for s_q in (176, 2539):
        for topk in (512, 640):
            q, kv, idx, lens = build(s_q, topk, seed=s_q * 10 + topk)
            us = device_us(lambda: call(q, kv, idx, lens))
            print(f"RESULT s_q={s_q} topk={topk} us={us:.1f}", flush=True)
            del q, kv, idx, lens


if __name__ == "__main__":
    main()
