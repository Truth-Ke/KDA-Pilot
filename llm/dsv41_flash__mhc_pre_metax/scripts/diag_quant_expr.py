import os, sys, torch
root=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0,root)
torch.cuda.set_device(0); dev=torch.device("cuda:0")
from eval import deployed as D
from sglang.kernels.ops.quantization.int8_kernel import per_token_quant_int8
M=1024; H,HC,K=5120,4,20480
g=torch.Generator(device=dev).manual_seed(4000+M)
res=torch.randn(M,HC,H,generator=g,device=dev).to(torch.bfloat16).contiguous()
fn=(torch.randn(24,K,generator=g,device=dev)*0.02).float().contiguous()
sc=torch.ones(3,device=dev); base=torch.zeros(24,device=dev)
nw=((torch.randn(H,generator=g,device=dev)*0.02+1.0).to(torch.bfloat16)).contiguous()
pre=(torch.rand(M,HC,generator=g,device=dev)*0.8+0.1).float().contiguous()
po=torch.empty_like(pre)
_,_,rows=D.mhc_pre_delayed(res,fn,sc,base,1e-6,1e-6,1e-6,2.0,20,norm_weight=nw,norm_eps=1e-6,pre_mix_in=pre,pre_mix_out=po)
qt,st=per_token_quant_int8(rows)
x=rows.float()
amax=x.abs().amax(dim=-1,keepdim=True).clamp_min(1e-10)
def cmp(name,q):
    d=(q.to(torch.int16)-qt.to(torch.int16)).abs()
    print(f"{name:34s} n_diff={int((d!=0).sum())} max={int(d.max())}")
cmp("torch round(x*(127/amax))", torch.round(x*(127.0/amax)).clamp(-127,127).to(torch.int8))
cmp("torch round(x/(amax/127))", torch.round(x/(amax/127.0)).clamp(-127,127).to(torch.int8))
s=amax/127.0
cmp("torch round(x*recip(s))", torch.round(x*torch.reciprocal(s)).clamp(-127,127).to(torch.int8))
cmp("torch round(x*(127*recip(amax)))", torch.round(x*(127.0*torch.reciprocal(amax))).clamp(-127,127).to(torch.int8))
# scale check
print("scale torch vs triton bit_equal", torch.equal((amax/127.0), st.float().reshape(-1,1)))
# what our kernel computes
import importlib.util
spec=importlib.util.spec_from_file_location("ext",os.path.join(root,"src/mhc_pre_ext.py")); ext=importlib.util.module_from_spec(spec); spec.loader.exec_module(ext)
_,_,xq,so,_=ext.mhc_pre_candidate_ext(res,fn,sc,base,1e-6,1e-6,1e-6,2.0,20,norm_weight=nw,norm_eps=1e-6,pre_mix_in=pre,pre_mix_out=None,quant_mode="int8")
d=(xq.to(torch.int16)-qt.to(torch.int16)).abs()
print("our kernel vs triton", int((d!=0).sum()), int(d.max()))
# which torch variant matches our kernel?
for name,q in (("v1",torch.round(x*(127.0/amax)).clamp(-127,127).to(torch.int8)),
               ("v2",torch.round(x/(amax/127.0)).clamp(-127,127).to(torch.int8)),
               ("v3",torch.round(x*torch.reciprocal(s)).clamp(-127,127).to(torch.int8)),
               ("v4",torch.round(x*(127.0*torch.reciprocal(amax))).clamp(-127,127).to(torch.int8))):
    d=(q.to(torch.int16)-xq.to(torch.int16)).abs(); print("our vs",name,int((d!=0).sum()))
