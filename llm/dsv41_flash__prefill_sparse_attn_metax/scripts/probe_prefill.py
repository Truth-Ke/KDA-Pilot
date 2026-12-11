"""Profile the deployed flash_mla sparse-prefill kernel on GPU7.

Synthetic but contract-faithful: q [s_q,64,512] bf16, kv [s_kv,1,512] bf16,
indices [s_q,1,640] int32, topk_length [s_q] int32. Compares device time with
the production trace, tests the internal indices_all_valid_per_q hint, and
exports a trace with kernel resource args.
"""
import sys
import time

import torch

import flash_mla
import flash_mla_cuda

torch.set_grad_enabled(False)
DEV = torch.device("cuda:0")
H_Q, D_QK, D_V, TOPK, S_KV = 64, 512, 512, 640, 8192


def build(s_q, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    q = torch.randn((s_q, H_Q, D_QK), generator=g).bfloat16().cuda().contiguous()
    kv = torch.randn((S_KV, 1, D_QK), generator=g).bfloat16().cuda().contiguous()
    idx = torch.randint(0, S_KV, (s_q, 1, TOPK), generator=g, dtype=torch.int32).cuda().contiguous()
    lens = torch.full((s_q,), TOPK, dtype=torch.int32).cuda()
    return q, kv, idx, lens


def call_pub(q, kv, idx, lens):
    return flash_mla.flash_mla_sparse_fwd(
        q, kv, idx, sm_scale=1.0 / (D_QK ** 0.5), d_v=D_V, topk_length=lens)[0]


def call_ext(q, kv, idx, lens, hint):
    return flash_mla_cuda.sparse_prefill_fwd(
        q, kv, idx, 1.0 / (D_QK ** 0.5), D_V, None, lens, hint, None, 0,
        None, None, None)[0]


def prof(fn, iters=5):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as p:
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
    rows = {}
    for ev in p.key_averages():
        if ev.device_time_total > 0 and ("sparse_attn" in ev.key or "flash" in ev.key):
            rows[ev.key] = (ev.count, ev.device_time_total)
    return rows


def main():
    print("flash_mla", flash_mla.__version__)
    for s_q in (176, 2539):
        q, kv, idx, lens = build(s_q, seed=s_q)
        out = call_pub(q, kv, idx, lens)
        torch.cuda.synchronize()
        rows = prof(lambda: call_pub(q, kv, idx, lens))
        for k, (n, us) in rows.items():
            print(f"[s_q={s_q}] {us / n:.1f} us/call n={n}  {k[:80]}")
        del out
    # internal all-valid hint: same all-valid indices, True vs False
    s_q = 2539
    q, kv, idx, lens = build(s_q, seed=1)
    hint_f = torch.zeros((s_q, 1), dtype=torch.bool, device=DEV)
    hint_t = torch.ones((s_q, 1), dtype=torch.bool, device=DEV)
    o_f = call_ext(q, kv, idx, lens, hint_f)
    o_t = call_ext(q, kv, idx, lens, hint_t)
    torch.cuda.synchronize()
    eq = torch.equal(o_f, o_t)
    us_f = prof(lambda: call_ext(q, kv, idx, lens, hint_f))["..."][1] if False else None
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as p:
        for _ in range(3):
            call_ext(q, kv, idx, lens, hint_f)
        torch.cuda.synchronize()
    tf = sum(ev.device_time_total for ev in p.key_averages() if ev.device_time_total > 0)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as p:
        for _ in range(3):
            call_ext(q, kv, idx, lens, hint_t)
        torch.cuda.synchronize()
    tt = sum(ev.device_time_total for ev in p.key_averages() if ev.device_time_total > 0)
    print(f"hint False vs True: {tf/3:.1f} vs {tt/3:.1f} us/call, bitwise_equal={eq}")
    # trace export with resource args
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as p:
        call_pub(q, kv, idx, lens)
        torch.cuda.synchronize()
    p.export_chrome_trace("/tmp/prefill_sparse.json")
    print("wrote /tmp/prefill_sparse.json")
    # sustained phase for mx-smi sampling
    print(f"PHASE_START {time.time():.3f}", flush=True)
    t0 = time.time(); n = 0
    while time.time() - t0 < 6.0:
        call_pub(q, kv, idx, lens)
        n += 1
    torch.cuda.synchronize()
    print(f"PHASE_END {time.time():.3f} steps={n} wall_ms_per_call={6000.0/max(n,1):.3f}", flush=True)


if __name__ == "__main__":
    main()
