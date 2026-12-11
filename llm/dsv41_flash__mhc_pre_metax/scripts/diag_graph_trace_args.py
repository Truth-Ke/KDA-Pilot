import importlib.util, os, sys, torch, json
root=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, root)
torch.cuda.set_device(0)
dev=torch.device("cuda:0")
H,HC,K=5120,4,20480
spec=importlib.util.spec_from_file_location("cand", os.path.join(root,"src/candidate.py"))
cand=importlib.util.module_from_spec(spec); spec.loader.exec_module(cand)

M=int(sys.argv[1]) if len(sys.argv)>1 else 384
g=torch.Generator(device=dev).manual_seed(1000+M)
res=torch.randn(M,HC,H,generator=g,device=dev).to(torch.bfloat16).contiguous()
fn=(torch.randn(24,K,generator=g,device=dev)*0.02).float().contiguous()
sc=torch.ones(3,device=dev); base=torch.zeros(24,device=dev)
nw=((torch.randn(H,generator=g,device=dev)*0.02+1.0).to(torch.bfloat16)).contiguous()
call=lambda: cand.run(res,fn,sc,base,1e-6,1e-6,1e-6,2.0,20,norm_weight=nw,norm_eps=1e-6)
for _ in range(5): call()
torch.cuda.synchronize()

def grab(tag, runner, n=5):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(n): runner()
    torch.cuda.synchronize()
    path=f"/tmp/graph_args_{tag}.json"
    prof.export_chrome_trace(path)
    d=json.load(open(path))
    evs=[e for e in d["traceEvents"] if e.get("cat")=="kernel" and "stats" in e.get("name","")]
    if evs:
        e=evs[0]
        print(tag, "n",len(evs), "name",e["name"][:30], "dur",e["dur"],
              "grid",e["args"].get("grid"), "block",e["args"].get("block"),
              "shmem",e["args"].get("shared memory"), "regs",e["args"].get("registers per thread"),
              "queued",e["args"].get("queued"))
    else:
        print(tag,"no stats events", [e.get("name") for e in d["traceEvents"] if e.get("cat")=="kernel"][:4])

grab("eager", call)
gr=torch.cuda.CUDAGraph()
with torch.cuda.graph(gr): cap=call()
torch.cuda.synchronize()
grab("graph", gr.replay)
