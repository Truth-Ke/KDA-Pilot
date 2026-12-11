import gzip, json, sys, collections, statistics as st
p=sys.argv[1]
with gzip.open(p,"rt") as f: d=json.load(f)
ev=d["traceEvents"]
steps=[e for e in ev if e.get("cat")=="gpu_user_annotation" and e.get("name","").startswith("step[")]
# one marker per step; pick markers with positive dur
bytype=collections.defaultdict(list)
for s in steps:
    if s["dur"]<=0: continue
    bytype[s["name"]].append(s)
names=["_stats_kernel","_fuse_kernel","mhc_post_tilelang_split_hidden_kernel","_per_token_quant_int8",
       "MacaHcPrenormGemm","mhc_pre_big_fuse_ext_kernel"]
def inwin(s,nm):
    t0,t1=s["ts"],s["ts"]+s["dur"]
    return [e for e in ev if e.get("cat")=="kernel" and nm==e["name"] and t0<=e["ts"]<=t1]
print("step type | n_steps | kernel: calls/step, ms/step")
for label,ss in bytype.items():
    if not ss: continue
    print(f"== {label}  n_steps={len(ss)}")
    for nm in names:
        counts=[]; sums=[]
        for s in ss:
            xs=inwin(s,nm)
            counts.append(len(xs)); sums.append(sum(x["dur"] for x in xs)/1000.0)
        tot=sum(counts)
        if tot==0: continue
        print(f"   {nm[:60]:60s} calls/step median={st.median(counts):.1f} range={min(counts)}-{max(counts)}  ms/step median={st.median(sums):.4f} range={min(sums):.4f}-{max(sums):.4f}")
# grid breakdown for quant and post at VERIFY bs=15
for label in ("step[VERIFY bs=1]","step[VERIFY bs=15]"):
    ss=bytype.get(label,[])
    if not ss: continue
    s=ss[len(ss)//2]
    for nm in ("_per_token_quant_int8","mhc_post_tilelang_split_hidden_kernel"):
        xs=[e for e in ev if e.get("cat")=="kernel" and e["name"]==nm and s["ts"]<=e["ts"]<=s["ts"]+s["dur"]]
        g=collections.Counter(tuple(e["args"].get("grid",[])) for e in xs)
        durs=collections.Counter(round(e["dur"],1) for e in xs)
        print(label,nm,"n",len(xs),"grids",dict(g.most_common(5)),"dur_top",dict(durs.most_common(6)))
