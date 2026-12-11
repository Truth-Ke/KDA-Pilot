import gzip, json, sys, collections, statistics as st
p = sys.argv[1]
with gzip.open(p, "rt") as f:
    d = json.load(f)
ev = d["traceEvents"]

def med(xs): return st.median(xs) if xs else None
by = collections.defaultdict(list)
for e in ev:
    if e.get("cat") != "kernel": continue
    n = e["name"]
    g = tuple(e.get("args",{}).get("grid",[]))
    if n in ("_fuse_kernel","_stats_kernel"):
        by[(n, g[0] if g else None)].append(e["dur"])
    elif "MacaHcPrenormGemm" in n:
        by[("deepgemm_prenorm", g[0] if g else None)].append(e["dur"])
    elif n.startswith("mhc_pre_big_fuse_ext_kernel"):
        by[("mhc_big_fuse_ext", g[0] if g else None)].append(e["dur"])
    elif n == "mhc_pre_big_fuse_kernel_kernel":
        by[("mhc_big_fuse_legacy", g[0] if g else None)].append(e["dur"])
print("kernel, grid0/count, n, median_us, mean_us, min_us, max_us")
for k, xs in sorted(by.items(), key=lambda kv: str(kv[0])):
    print(f"{k[0]:>26} grid0={k[1]:<6} n={len(xs):<5} med={med(xs):8.2f} mean={st.mean(xs):8.2f} min={min(xs):8.2f} max={max(xs):9.2f}")
# step markers
steps = [e for e in ev if e.get("cat")=="gpu_user_annotation" and e.get("name","").startswith("step[")]
print("=== step markers ===")
cnt = collections.Counter(e["name"] for e in steps)
for n,c in cnt.items(): print(c, n)
# fuse durations by step window: for VERIFY bs=15 markers, count fuse in window
def events_between(ts0, ts1, name):
    return [e["dur"] for e in ev if e.get("cat")=="kernel" and e["name"]==name and ts0<=e["ts"]<=ts1]
for label in ("step[VERIFY bs=15]","step[VERIFY bs=1]","step[EXTEND bs=14 toks=2539]","step[EXTEND bs=1 toks=176]"):
    ws=[e for e in steps if e["name"]==label]
    if not ws: continue
    w=ws[0]
    ts0,ts1=w["ts"],w["ts"]+w["dur"]
    for nm in ("_fuse_kernel","_stats_kernel"):
        xs=events_between(ts0,ts1,nm)
        print(label, nm, "n",len(xs),"sum_us",round(sum(xs),1),"med",round(med(xs),2) if xs else None)
    for nm in ("MacaHcPrenormGemm","mhc_pre_big_fuse_ext_kernel"):
        xs=[e["dur"] for e in ev if e.get("cat")=="kernel" and nm in e["name"] and ts0<=e["ts"]<=ts1]
        print(label, nm, "n",len(xs),"sum_us",round(sum(xs),1),"med",round(med(xs),2) if xs else None)
