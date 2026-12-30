import json, sys, glob, math, collections, re
N = "/mnt/umm/users/yinbaiqiao/q38/runs/q38-nt"
def rows(p): return {json.loads(l)["instance_id"]: json.loads(l) for l in open(p) if l.strip()}
new = sys.argv[1]; f = [N + "/nm/%s/episodes.jsonl" % new] + glob.glob(N + "/n3/*%s*/**/episodes.jsonl" % new, recursive=True)
print("files", [x[len(N):] for x in f])
for p in f:
    R = rows(p); t = [x for r in R.values() for x in r["turn_log"]]
    print("==", p[len(N):], "episodes", len(R), "success", sum(r["success"] for r in R.values()), "turns", len(t), "invalid", sum(r["invalid_turns"] for r in R.values()), "blocked", sum(r["blocked"] for r in R.values()), "end", dict(collections.Counter(r["end"] for r in R.values())))
    if p == f[0]: print("turn keys", sorted(t[0])); print({k: t[0][k] for k in t[0] if k not in ("reply",)})
    c = collections.Counter()
    for r in R.values():
        for x in r["turn_log"]:
            m = re.findall(r"-?\d+\.?\d*(?:e-?\d+)?", " ".join(x["actions"]).replace("forward_m", "").replace("right_m", "").replace("yaw_deg", ""))
            if len(m) < 3: c["unread"] += 1; continue
            a, b, y = map(float, m[:3]); kind = "turn only" if math.hypot(a, b) < 1e-6 and abs(y) > 0 else "move only" if abs(y) < 1e-6 else "both"
            bl = x.get("blocked"); bl = len(bl) if isinstance(bl, list) else bool(bl)
            c[(kind, "blocked" if bl else "free")] += 1
    print(dict((str(k), v) for k, v in c.items()))
old = sys.argv[2:]
ids = set(rows(f[0]))
for o in old:
    R = {k: v for k, v in rows(N + "/nm/%s/episodes.jsonl" % o).items() if k in ids}; c = collections.Counter()
    for r in R.values():
        for x in r["turn_log"]:
            kinds = {"turn" if "turn" in a else "move" for a in x["actions"]}; bl = x.get("blocked"); bl = len(bl) if isinstance(bl, list) else bool(bl)
            c[("+".join(sorted(kinds)), "blocked" if bl else "free")] += 1
    print("OLD", o, "episodes", len(R), "blocked", sum(r["blocked"] for r in R.values()), dict((str(k), v) for k, v in c.items()))
    print({k: (str(v)[:200]) for k, v in next(iter(R.values()))["turn_log"][0].items() if k != "reply"})
