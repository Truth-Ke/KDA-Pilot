import gzip, json, sys, statistics as st
p=sys.argv[1]
with gzip.open(p,"rt") as f: d=json.load(f)
ev=d["traceEvents"]
fuse=sorted([e for e in ev if e.get("cat")=="kernel" and e["name"]=="_fuse_kernel"], key=lambda e:e["ts"])
print("fuse calls",len(fuse))
groups=[]
for i in range(0,len(fuse),79):
    chunk=fuse[i:i+79]
    if len(chunk)<79: break
    M=chunk[0]["args"]["grid"][0]
    t0=chunk[0]["ts"]; t1=chunk[-1]["ts"]+chunk[-1]["dur"]
    groups.append((M,t0,t1))
    print(f"group {len(groups)-1}: M={M} t0={t0:.1f} span_ms={(t1-t0)/1000:.2f}")
def kernels(nm,t0,t1):
    return [e for e in ev if e.get("cat")=="kernel" and e["name"]==nm and t0<=e["ts"]<=t1]
def post_quant_first_after(fuses,window=200.0):
    # first _per_token_quant_int8 after each fuse ends, within `window` us
    qs=sorted([e for e in ev if e.get("cat")=="kernel" and e["name"]=="_per_token_quant_int8"],key=lambda e:e["ts"])
    out=[]
    j=0
    for f in fuses:
        fend=f["ts"]+f["dur"]
        while j<len(qs) and qs[j]["ts"]<fend: j+=1
        if j<len(qs) and qs[j]["ts"]-fend<=window:
            out.append(qs[j])
    return out
byM={}
for M,t0,t1 in groups:
    fs=[e for e in fuse if t0<=e["ts"]<=t1]
    ps=kernels("mhc_post_tilelang_split_hidden_kernel",t0,t1)
    qs_all=kernels("_per_token_quant_int8",t0,t1)
    qs_M=[e for e in qs_all if tuple(e["args"].get("grid",[]))[:1]==(M,)]
    qfirst=post_quant_first_after(fs)
    rec={"M":M,"span_us":t1-t0,
         "post_n":len(ps),"post_ms":sum(e["dur"] for e in ps)/1000,
         "quant_all_n":len(qs_all),"quant_all_ms":sum(e["dur"] for e in qs_all)/1000,
         "quant_M_n":len(qs_M),"quant_M_ms":sum(e["dur"] for e in qs_M)/1000,
         "quant_first_n":len(qfirst),"quant_first_ms":sum(e["dur"] for e in qfirst)/1000}
    byM.setdefault(M,[]).append(rec)
for M,rs in sorted(byM.items()):
    print(f"\n== VERIFY M={M} groups={len(rs)}")
    for k in ("post_n","post_ms","quant_all_n","quant_all_ms","quant_M_n","quant_M_ms","quant_first_n","quant_first_ms"):
        vals=[r[k] for r in rs]
        print(f"   {k:14s} median={st.median(vals):.2f} range={min(vals):.2f}-{max(vals):.2f}")
