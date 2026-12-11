import importlib.util, os, sys, torch, json
root=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, root)
torch.cuda.set_device(0)
dev=torch.device("cuda:0")
spec=importlib.util.spec_from_file_location("cand", os.path.join(root,"src/candidate.py"))
cand=importlib.util.module_from_spec(spec); spec.loader.exec_module(cand)

H,HC,K=5120,4,20480
def bench(M):
    g=torch.Generator(device=dev).manual_seed(1000+M)
    res=torch.randn(M,HC,H,generator=g,device=dev).to(torch.bfloat16).contiguous()
    fn=(torch.randn(24,K,generator=g,device=dev)*0.02).float().contiguous()
    sc=torch.ones(3,device=dev); base=torch.zeros(24,device=dev)
    nw=((torch.randn(H,generator=g,device=dev)*0.02+1.0).to(torch.bfloat16)).contiguous()
    call=lambda: cand.run(res,fn,sc,base,1e-6,1e-6,1e-6,2.0,20,norm_weight=nw,norm_eps=1e-6)
    for _ in range(5): call()
    torch.cuda.synchronize()
    # eager burst timing
    s=torch.cuda.Event(enable_timing=True); e=torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(50): call()
    e.record(); torch.cuda.synchronize()
    eager_us=s.elapsed_time(e)/50*1000
    # graph
    gr=torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr): cap=call()
    torch.cuda.synchronize()
    s.record()
    for _ in range(50): gr.replay()
    e.record(); torch.cuda.synchronize()
    graph_us=s.elapsed_time(e)/50*1000
    # profile the replay
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA],
        schedule=torch.profiler.schedule(wait=1,warmup=1,active=5,repeat=1)) as prof:
        for _ in range(7):
            gr.replay(); prof.step()
    torch.cuda.synchronize()
    ks=[]
    for ev in prof.key_averages():
        if ev.self_device_time_total>0:
            ks.append((ev.key[:70], int(ev.count), round(ev.self_device_time_total/max(ev.count,1),2)))
    print(f"M={M} eager_us={eager_us:.2f} graph_us={graph_us:.2f} graph_kernels={ks}", flush=True)
    del gr
    torch.cuda.empty_cache()

for M in (256,320,384,448,512): bench(M)
