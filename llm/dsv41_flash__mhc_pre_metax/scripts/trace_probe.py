import gzip, json, sys, collections
p = sys.argv[1]
with gzip.open(p, "rt") as f:
    d = json.load(f)
ev = d.get("traceEvents", [])
print("events", len(ev))
cats = collections.Counter((e.get("cat"), e.get("ph")) for e in ev)
for k, v in cats.most_common(12):
    print("cat/ph", k, v)
names = collections.Counter()
for e in ev:
    if e.get("cat") == "kernel":
        names[e.get("name", "")] += 1
print("=== kernel names (top 40) ===")
for n, c in names.most_common(40):
    print(c, n[:140])
# sample a fuse event
for e in ev:
    if e.get("cat") == "kernel" and ("fuse" in e.get("name","") or "stats" in e.get("name","")):
        print("=== sample ===")
        print(json.dumps(e, indent=1)[:2000])
        break
