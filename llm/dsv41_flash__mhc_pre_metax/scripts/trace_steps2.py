import gzip, json, sys, collections, statistics as st
p=sys.argv[1]
with gzip.open(p,"rt") as f: d=json.load(f)
ev=d["traceEvents"]
cpu=[e for e in ev if e.get("cat")=="user_annotation" and e.get("name","").startswith("step[") and e.get("dur",0)>0]
# CPU markers: keep first of each name occurrence; they delimit the step on the host
bytype=collections.defaultdict(list)
for s in cpu: bytype[s["name"]].append(s)
print("cpu step markers:", {k:len(v) for k,v in bytype.items()})
def kern(nm,t0,t1):
    return [e for e in ev if e.get("cat")=="kernel" and e["name"]==nm and t0<=e["ts"]<=t1]
for label,ss in bytype.items():
    ss=sorted(ss,key=lambda e:e["ts"])
    post=[]; qcomb=[]; qall=[]; qcomb_n=[]; post_n=[]
    for s in ss:
        t0,t1=s["ts"],s["ts"]+s["dur"]
        M = 4 if "bs=1" in label else (60 if "bs=15" in label else None)
        ps=kern("mhc_post_tilelang_split_hidden_kernel",t0,t1)
        post_n.append(len(ps)); post.append(sum(e["dur"] for e in ps)/1000)
        qs=kern("_per_token_quant_int8",t0,t1)
        qall.append(sum(e["dur"] for e in qs)/1000)
        qc=[e for e in qs if M is not None and tuple(e["args"].get("grid",[]))[:1]==(M,)]
        qcomb_n.append(len(qc)); qcomb.append(sum(e["dur"] for e in qc)/1000)
    def rep(nm,xs): 
        print(f"   {nm:34s} n/step med={st.median(xs):.1f} rng={min(xs)}-{max(xs)}  ms/step med={st.median(xs):.4f}")
    print(f"== {label} steps={len(ss)}")
    print(f"   post calls/step med={st.median(post_n):.0f} rng={min(post_n)}-{max(post_n)}  ms/step med={st.median(post):.4f} rng={min(post):.4f}-{max(post):.4f}")
    print(f"   quant(grid=M) calls/step med={st.median(qcomb_n):.0f} rng={min(qcomb_n)}-{max(qcomb_n)}  ms/step med={st.median(qcomb):.4f} rng={min(qcomb):.4f}-{max(qcomb):.4f}")
    print(f"   quant(all) ms/step med={st.median(qall):.4f} rng={min(qall):.4f}-{max(qall):.4f}")
