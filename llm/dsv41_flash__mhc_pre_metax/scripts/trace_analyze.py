import gzip, json, sys, collections
p = sys.argv[1]
with gzip.open(p, "rt") as f:
    d = json.load(f)
ev = d["traceEvents"]

ua = collections.Counter(e.get("name","") for e in ev if e.get("cat")=="user_annotation")
print("=== user_annotation top ===")
for n,c in ua.most_common(15): print(c, n[:120])
ga = collections.Counter(e.get("name","") for e in ev if e.get("cat")=="gpu_user_annotation")
print("=== gpu_user_annotation top ===")
for n,c in ga.most_common(15): print(c, n[:120])
print("=== kernel names with mhc/big/fuse/deepgemm/tf32 ===")
kn = collections.Counter(e["name"] for e in ev if e.get("cat")=="kernel")
for n,c in kn.most_common():
    if any(s in n.lower() for s in ("mhc","big_fuse","deepgemm","tf32","prenorm","fuse_kernel","stats_kernel")):
        print(c, n[:160])
# fuse events sample args
fs=[e for e in ev if e.get("cat")=="kernel" and e.get("name")=="_fuse_kernel"]
print("=== fuse count", len(fs))
print(json.dumps(fs[0], indent=1)[:1500])
grids = collections.Counter(tuple(e["args"].get("grid",[])) for e in fs)
print("=== fuse grid top ===")
for g,c in grids.most_common(25): print(c, g)
