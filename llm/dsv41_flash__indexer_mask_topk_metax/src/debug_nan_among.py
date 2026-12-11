import os, torch
os.environ["SGLANG_OPT_DSV4_CAND_TOPK_JIT"] = "1"
from sglang.kernels.ops.attention.dsv4.candidate_blocks import (
    select_candidate_block_mask, topk_among_blocks)
import torch.nn.functional as F
LMAX=1_000_448; dev=torch.device("cuda:0")
rows, lens_v, k, B = 8, 8192, 512, 8
g=torch.Generator(device="cpu").manual_seed(35)
s=torch.randn((rows,LMAX),generator=g); s[:, ::997]=float("nan")
s=s.to(dev)
cols=torch.arange(LMAX,device=dev)
lens=torch.full((rows,),lens_v,dtype=torch.int64,device=dev)
scores=s.masked_fill(cols[None,:]>=lens[:,None],-float("inf"))
blocks,_=select_candidate_block_mask(scores,lens,2048,B)

def old(scores,lens,blocks,k,bs):
    rows,width=scores.shape; n=blocks.shape[1]
    if width%bs: scores=F.pad(scores,(0,-width%bs),value=-torch.inf)
    nb=scores.shape[1]//bs
    by=scores.unflatten(1,(nb,bs)); b64=blocks.to(torch.int64); ids=b64.clamp(0,nb-1)
    cand=by.gather(1,ids[:,:,None].expand(rows,n,bs))
    offs=torch.arange(bs,device=scores.device,dtype=lens.dtype)
    room=lens[:,None]-b64*bs
    drop=(offs[None,None,:]>=room[:,:,None])|(b64<0)[:,:,None]
    cand.masked_fill_(drop,-torch.inf); flat=cand.flatten(1)
    top=flat.topk(min(k,flat.shape[1]),dim=-1,sorted=False)
    bp=top.indices//bs
    picked=b64.gather(1,bp)*bs+(top.indices-bp*bs)
    picked=picked.masked_fill(top.values==-torch.inf,-1)
    if picked.shape[1]<k: picked=F.pad(picked,(0,k-picked.shape[1]),value=-1)
    return picked

po=old(scores,lens,blocks,k,B)
pn=topk_among_blocks(scores,lens,blocks,k,B)
def vals(p):
    r=p>=0; c=p.clamp(0,scores.shape[1]-1)
    v=torch.gather(scores,1,c); return torch.where(r,v,torch.full_like(v,-float("inf")))
vo,vn=vals(po),vals(pn)
print("nan picks old/new:", int(torch.isnan(vo).sum()), int(torch.isnan(vn).sum()))
print("neg1 old/new:", int((po<0).sum()), int((pn<0).sum()))
so=torch.sort(torch.nan_to_num(vo,nan=float("inf")),1).values
sn=torch.sort(torch.nan_to_num(vn,nan=float("inf")),1).values
diff=(so!=sn)
print("differing rows:", int(diff.any(1).sum()), "differing cells:", int(diff.sum()))
r=int(diff.any(1).nonzero()[0]) if diff.any() else -1
if r>=0:
    print("row", r, "old head", so[r,:8].tolist())
    print("row", r, "new head", sn[r,:8].tolist())
    print("row", r, "old min/max", float(so[r].min()), float(so[r].max()))
    print("row", r, "new min/max", float(sn[r].min()), float(sn[r].max()))
