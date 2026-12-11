import importlib.util, os, sys, torch
root=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0,root)
torch.cuda.set_device(0); dev=torch.device("cuda:0")
spec=importlib.util.spec_from_file_location("ext",os.path.join(root,"src/mhc_pre_ext.py")); ext=importlib.util.module_from_spec(spec); spec.loader.exec_module(ext)
H,HC,K=5120,4,20480
for M in (4,60,2539,4096):
    g=torch.Generator(device=dev).manual_seed(7000+M)
    res=torch.randn(M,HC,H,generator=g,device=dev).to(torch.bfloat16).contiguous()
    fn=(torch.randn(24,K,generator=g,device=dev)*0.02).float().contiguous()
    sc=torch.ones(3,device=dev); base=torch.zeros(24,device=dev)
    nw=((torch.randn(H,generator=g,device=dev)*0.02+1.0).to(torch.bfloat16)).contiguous()
    pre=(torch.rand(M,HC,generator=g,device=dev)*0.8+0.1).float().contiguous()
    call=lambda: ext.mhc_pre_candidate_ext(res,fn,sc,base,1e-6,1e-6,1e-6,2.0,20,norm_weight=nw,norm_eps=1e-6,pre_mix_in=pre,pre_mix_out=None,quant_mode="int8")
    eager=call(); torch.cuda.synchronize(); eager=[t.clone() for t in eager]
    gr=torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr): cap=call()
    gr.replay(); torch.cuda.synchronize(); rep=[t.clone() for t in cap]
    eq=all(bool(torch.equal(a,b)) for a,b in zip(eager,rep))
    # post graph check
    x=torch.randn(M,H,generator=g,device=dev).to(torch.bfloat16).contiguous()
    pm=(torch.rand(M,HC,1,generator=g,device=dev)*1.5).float().contiguous()
    cb=(torch.rand(M,HC,HC,generator=g,device=dev)).float().contiguous()
    pcall=lambda: ext.mhc_post_candidate(x,res,pm,cb)
    pe=pcall(); torch.cuda.synchronize(); pe=pe.clone()
    gr2=torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr2): pc=pcall()
    gr2.replay(); torch.cuda.synchronize(); pr=pc.clone()
    print(f"M={M} epilogue_graph_eq_eager={eq} post_graph_eq_eager={bool(torch.equal(pe,pr))}", flush=True)
    del gr,gr2
