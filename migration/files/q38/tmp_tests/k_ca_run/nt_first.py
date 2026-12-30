import json, re, collections
N = "/mnt/umm/users/yinbaiqiao/q38/runs/q38-nt/nm/"
def rows(n): return {json.loads(l)["instance_id"]: json.loads(l) for l in open(N + n + "/episodes.jsonl") if l.strip()}
def key(p): return tuple(round(v, 3) for v in p)
new = rows("Q38CA-smoke-cad-base"); old = {}
import os
for o in os.listdir(N):
    if o.startswith("Q38CA") or not os.path.isfile(N + o + "/episodes.jsonl"): continue
    for i, r in rows(o).items():
        if i not in new: continue
        for x in r["turn_log"]:
            b = x.get("blocked") or []; e = x.get("executed") or []
            if not e: continue
            a = e[0]
            if "turn" in a: old[(i, key(x["pose_before"]), "L" if "left" in a else "R")] = bool(b) and x["pose_after"] == x["pose_before"]
c = collections.Counter(); bad = []; ang = collections.Counter()
for i, r in new.items():
    for x in r["turn_log"]:
        d = x.get("delta_run")
        if not d: continue
        f, s, y = d["requested"]
        if abs(f) + abs(s) > 1e-6 or not y: continue
        if d["blocked"]: ang[int(abs(d["executed"][2]) // 20) * 20] += 1
        k = (i, key(x["pose_before"]), "L" if y > 0 else "R")
        if k in old:
            stuck20 = d["blocked"] and abs(d["executed"][2]) < 20 - 1e-6; c[("old blocked" if old[k] else "old free", "new stopped before 20" if stuck20 else "new passed 20")] += 1
            if old[k] != stuck20: bad.append((i, x["turn"], d["requested"], d["executed"], x["blocked"][:1]))
print("same pose, same side:", {str(k): v for k, v in c.items()}); print("degrees done before the stop:", dict(ang))
for b in bad[:12]: print(b)
b1 = [(x["delta_run"]["requested"], x["delta_run"]["executed"]) for r in new.values() for x in r["turn_log"] if x.get("delta_run") and not x["delta_run"]["blocked"]][:4]; print("free examples", b1)
