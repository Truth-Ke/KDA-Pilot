import importlib.util, os, sys, torch, json
root=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, root)
torch.cuda.set_device(0)
from src import cases as C
spec=importlib.util.spec_from_file_location("cand", os.path.join(root,"src/candidate.py"))
cand=importlib.util.module_from_spec(spec); spec.loader.exec_module(cand)

def ma(a,b):
    a=a.detach().cpu().float(); b=b.detach().cpu().float()
    if a.shape!=b.shape:
        a=a.reshape(b.shape)
    return float((a-b).abs().max().item())

for name in ("main","guard_m1","guard_m128"):
    case=C.BY_NAME[name]
    inp=C.make_inputs(case); g=C.to_device(inp, torch.device("cuda:0"))
    ref=C.reference(inp)
    outs=[]
    for i in range(4):
        o=C.call(cand.run,g)
        torch.cuda.synchronize()
        outs.append(tuple(t.detach().clone() for t in o))
    rep=[all(bool(torch.equal(a,b)) for a,b in zip(outs[0],outs[j])) for j in range(4)]
    print(name,"M",case["M"],"repeat_vs_first",rep,
          "y_vs_ref",[round(ma(o[2],ref[2]),5) for o in outs],
          "comb_vs_ref",[round(ma(o[1],ref[1]),6) for o in outs])
