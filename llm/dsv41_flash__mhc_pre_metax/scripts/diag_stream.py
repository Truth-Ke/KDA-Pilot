import importlib.util, os, sys, torch, triton, collections
root=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, root)
torch.cuda.set_device(0)
from src import cases as C

def load_cand(disable_precompiled):
    spec=importlib.util.spec_from_file_location("cand", os.path.join(root,"src/candidate.py"))
    cand=importlib.util.module_from_spec(spec); spec.loader.exec_module(cand)
    if disable_precompiled:
        def boom(*a, **k):
            raise RuntimeError("precompiled warmup disabled")
        triton.JITFunction.warmup = boom
        cand._LAUNCHERS.clear()
    return cand

def eq(a,b): return all(bool(torch.equal(x,y)) for x,y in zip(a,b))

def run_case(M, disable):
    case={"name":"x","M":M,"seed":101,"weight":1.0}
    inp=C.make_inputs(case); g=C.to_device(inp, torch.device("cuda:0"))
    cand=load_cand(disable)
    # sync each call
    o_sync=[tuple(t.detach().clone() for t in C.call(cand.run,g)) for _ in range(3)]
    torch.cuda.synchronize()
    # async back-to-back with in-stream clones
    outs=[]
    for _ in range(8):
        o=C.call(cand.run,g)
        outs.append(tuple(t.clone() for t in o))
    torch.cuda.synchronize()
    async_ok=[eq(outs[0],o) for o in outs]
    # graph capture after explicit sync; replay twice
    torch.cuda.synchronize()
    gr=torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        cap=C.call(cand.run,g)
    torch.cuda.synchronize()
    gr.replay(); torch.cuda.synchronize()
    r1=tuple(t.detach().clone() for t in cap)
    gr.replay(); torch.cuda.synchronize()
    r2=tuple(t.detach().clone() for t in cap)
    return {
        "sync_repeat": [eq(o_sync[0],o) for o in o_sync],
        "async_repeat": async_ok,
        "graph_replay_repeat": eq(r1,r2),
        "graph_vs_sync": eq(r1,o_sync[0]),
    }

for disable in (False, True):
    for M in (4,10,60):
        r=run_case(M,disable)
        print("disable_precompiled=",disable,"M=",M,r)
