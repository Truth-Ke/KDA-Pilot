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
def probe(x_ptr, mul_ptr, prod_ptr, N: tl.constexpr, BLOCK: tl.constexpr):
    row=tl.program_id(0)
    cols=tl.arange(0,BLOCK); mask=cols<N
    x=tl.load(x_ptr+row*N+cols, mask=mask, other=0.0).to(tl.float32)
    absmax=tl.maximum(tl.max(tl.abs(x)),1e-10)
    mul=127/absmax
    tl.store(mul_ptr+row, mul)
    tl.store(prod_ptr+row*N+cols, x*mul, mask=mask)
mul=torch.empty((M,),dtype=torch.float32,device=dev); prod=torch.empty((M,H),dtype=torch.float32,device=dev)
probe[(M,)](rows,mul,prod,N=H,BLOCK=8192,num_warps=8)
torch.cuda.synchronize()
lib=ctypes.CDLL(os.path.abspath("build/mhc_ext/probe_quant.so"))
lib.probe_mul_launch.argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_int]+[ctypes.c_void_p]*5+[ctypes.c_void_p]
mr=torch.empty(M,device=dev); mc=torch.empty(M,device=dev); md=torch.empty(M,device=dev); sr=torch.empty(M,device=dev); sd=torch.empty(M,device=dev)
lib.probe_mul_launch(rows.data_ptr(),M,H,mr.data_ptr(),mc.data_ptr(),md.data_ptr(),sr.data_ptr(),sd.data_ptr(),torch.cuda.current_stream().cuda_stream)
torch.cuda.synchronize()
for name,v in (("mul __fdiv_rn",mr),("mul rcpf",mc),("mul /",md),("scale __fdiv_rn",sr),("scale /",sd)):
    print(f"{name:18s} bit_equal_to_triton={bool(torch.equal(v,mul)) if 'mul' in name else bool(torch.equal(v, (mul*0+1)))} n_diff={int((v!=mul).sum()) if 'mul' in name else 'n/a'}")
# products: triton prod vs our epilogue xq rounding cannot compare; test rounding variants
qt = prod
import importlib.util
spec=importlib.util.spec_from_file_location("cand", os.path.join(root,"scripts/quant_expr_triton.py"))
