import ctypes, os, sys, torch, triton, triton.language as tl
root=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0,root)
torch.cuda.set_device(0); dev=torch.device("cuda:0")
from eval import deployed as D
M,H,HC,K=1024,5120,4,20480
g=torch.Generator(device=dev).manual_seed(4000+M)
res=torch.randn(M,HC,H,generator=g,device=dev).to(torch.bfloat16).contiguous()
fn=(torch.randn(24,K,generator=g,device=dev)*0.02).float().contiguous()
sc=torch.ones(3,device=dev); base=torch.zeros(24,device=dev)
nw=((torch.randn(H,generator=g,device=dev)*0.02+1.0).to(torch.bfloat16)).contiguous()
pre=(torch.rand(M,HC,generator=g,device=dev)*0.8+0.1).float().contiguous(); po=torch.empty_like(pre)
_,_,rows=D.mhc_pre_delayed(res,fn,sc,base,1e-6,1e-6,1e-6,2.0,20,norm_weight=nw,norm_eps=1e-6,pre_mix_in=pre,pre_mix_out=po)
@triton.jit
def probe(x_ptr, prod_ptr, rnd_ptr, N: tl.constexpr, BLOCK: tl.constexpr):
    row=tl.program_id(0); cols=tl.arange(0,BLOCK); mask=cols<N
    x=tl.load(x_ptr+row*N+cols, mask=mask, other=0.0).to(tl.float32)
    absmax=tl.maximum(tl.max(tl.abs(x)),1e-10)
    mul=127/absmax
    p=x*mul
    tl.store(prod_ptr+row*N+cols, p, mask=mask)
    r=tl.extra.cuda.libdevice.round(p).to(tl.int8)
    tl.store(rnd_ptr+row*N+cols, r, mask=mask)
prod=torch.empty((M,H),dtype=torch.float32,device=dev); rnd=torch.empty((M,H),dtype=torch.int8,device=dev)
probe[(M,)](rows,prod,rnd,N=H,BLOCK=8192,num_warps=8); torch.cuda.synchronize()
lib=ctypes.CDLL(os.path.abspath("build/mhc_ext/probe_round.so"))
lib.probe_round_launch.argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_int]+[ctypes.c_void_p]*4+[ctypes.c_void_p]
outs=[torch.empty((M,H),dtype=torch.int8,device=dev) for _ in range(4)]
lib.probe_round_launch(prod.data_ptr(),M,H,*[o.data_ptr() for o in outs],torch.cuda.current_stream().cuda_stream)
torch.cuda.synchronize()
for name,o in zip(("rn(even)","roundf(away)","nearbyint(even)","rint(even)"),outs):
    d=(o.to(torch.int16)-rnd.to(torch.int16)).abs()
    print(f"{name:18s} n_diff={int((d!=0).sum())} max={int(d.max())}")
# also compare the real triton quant to our variants on the same rows
from sglang.kernels.ops.quantization.int8_kernel import per_token_quant_int8
qt,_=per_token_quant_int8(rows)
for name,o in zip(("rn","roundf","nearbyint","rint"),outs):
    d=(o.to(torch.int16)-qt.to(torch.int16)).abs(); print(f"vs real triton {name:10s} n_diff={int((d!=0).sum())}")
lib2=ctypes.CDLL(os.path.abspath("build/mhc_ext/probe_round2.so"))
lib2.probe_round2_launch.argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p]
m=torch.empty((M,H),dtype=torch.int8,device=dev); f=torch.empty((M,H),dtype=torch.int8,device=dev)
lib2.probe_round2_launch(prod.data_ptr(),M,H,m.data_ptr(),f.data_ptr(),torch.cuda.current_stream().cuda_stream)
torch.cuda.synchronize()
for name,o in (("manual half-away",m),("floor/ceil half-away",f)):
    d=(o.to(torch.int16)-qt.to(torch.int16)).abs(); print(f"vs real triton {name:18s} n_diff={int((d!=0).sum())} max={int(d.max())}")
