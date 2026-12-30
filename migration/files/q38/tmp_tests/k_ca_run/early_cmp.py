"""early_cmp.py FOLDER OTHER...: same tasks only: solved, turns, end reasons, long/short; and the size of delta requests."""
import json, sys, collections as C, statistics as S
def rows(p): return {r["task_id"]: r for r in map(json.loads, filter(str.strip, open(p + "/results.jsonl")))}
a = rows(sys.argv[1]); ids = set(a)
for p in sys.argv[1:]:
    b = {k: v for k, v in rows(p).items() if k in ids}; n = len(b)
    L = [r for r in b.values() if r["d_star"] > 5]; ok = lambda x: sum(bool(r["success"]) for r in x)
    print(p.split("/")[-1], "solved %d/%d" % (ok(b.values()), n), "long %d/%d" % (ok(L), len(L)), "turns %.2f" % S.mean(len(r["trajectory"]) for r in b.values()), dict(C.Counter(r["end_reason"] for r in b.values())))
    u = [t["delta"]["charged"] for r in b.values() for t in r["trajectory"] if t.get("delta")]
    if u:
        q = [t["delta"]["requested"] for r in b.values() for t in r["trajectory"] if t.get("delta") and t["delta"].get("requested")]
        d = [(x*x+y*y)**.5 for x, y, _ in q]; w = [abs(z) for *_, z in q]
        print("   units per turn: quartiles", [round(x, 2) for x in S.quantiles(u, n=4)], "move m", [round(x, 2) for x in S.quantiles(d, n=4)], "yaw deg", [round(x, 1) for x in S.quantiles(w, n=4)], "share under 0.5 units %.2f" % (sum(x < .5 for x in u)/len(u)))
