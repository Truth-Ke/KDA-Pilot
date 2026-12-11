import importlib.util, os, sys, torch, json, statistics as st
root=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, root)
torch.cuda.set_device(0)
dev=torch.device("cuda:0")
H,HC,K=5120,4,20480
spec=importlib.util.spec_from_file_location("cand", os.path.join(root,"src/candidate.py"))
cand=importlib.util.module_from_spec(spec); spec.loader.exec_module(cand)

def make(M, seed):
    g=torch.Generator(device=dev).manual_seed(seed)
    res=torch.randn(M,HC,H,generator=g,device=dev).to(torch.bfloat16).contiguous()
    fn=(torch.randn(24,K,generator=g,device=dev)*0.02).float().contiguous()
    sc=torch.ones(3,device=dev); base=torch.zeros(24,device=dev)
    nw=((torch.randn(H,generator=g,device=dev)*0.02+1.0).to(torch.bfloat16)).contiguous()
    return lambda: cand.run(res,fn,sc,base,1e-6,1e-6,1e-6,2.0,20,norm_weight=nw,norm_eps=1e-6)

def evwin(runner, reps):
    s=torch.cuda.Event(enable_timing=True); e=torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(reps): runner()
    e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e)/reps*1000

def prof_raw(runner, n=5):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(n): runner()
    torch.cuda.synchronize()
    path="/tmp/m384_raw.json"; prof.export_chrome_trace(path)
    d=json.load(open(path))
    out={}
    for e in d["traceEvents"]:
        if e.get("cat")!="kernel": continue
        nm=e["name"]
        key="_stats_kernel" if nm=="_stats_kernel" else ("_fuse_kernel" if nm=="_fuse_kernel" else nm[:40])
        out.setdefault(key,[]).append((round(e["dur"],1), tuple(e["args"].get("grid",[])), tuple(e["args"].get("block",[])), e["args"].get("blocks per SM"), e["args"].get("est. achieved occupancy %")))
    return out

for M in (60, 320, 384, 448, 512, 4096):
    call=make(M, 1000+M)
    for _ in range(8): call()
    torch.cuda.synchronize()
    e1=evwin(call, 30)
    gr=torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr): cap=call()
    torch.cuda.synchronize()
    g1=evwin(gr.replay, 30)
    e2=evwin(call, 30); g2=evwin(gr.replay, 30)
    pr_e=prof_raw(call,3); pr_g=prof_raw(gr.replay,3)
    print(f"M={M} eager_us={e1:.1f}/{e2:.1f} graph_us={g1:.1f}/{g2:.1f}")
    for tag,pr in (("eager",pr_e),("graph",pr_g)):
        for k,v in pr.items():
            durs=[x[0] for x in v]
            print(f"   {tag:5s} {k:14s} durs={durs} grid/block={v[0][1]}/{v[0][2]} blk/SM={v[0][3]} occ={v[0][4]}")
    del gr; torch.cuda.empty_cache()
