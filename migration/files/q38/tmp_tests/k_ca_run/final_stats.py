"""Demo statistics from the released training files themselves (read only)."""
import json, math, re, sys
D, C0 = sys.argv[1], sys.argv[2]
def turns(p):
    for l in open(p):
        r = json.loads(l)
        yield [m["content"] for m in r["messages"] if m["role"] == "assistant"]
def q(v, p): v = sorted(v); return round(v[min(len(v) - 1, int(p * len(v)))], 2)
T, U, F, R, Y, per_demo = [], [], [], [], [], []
both = move = rot = off = 0
n = {}
for sp in ("train", "val"):
    k = 0
    for a in turns(f"{D}/lf_json_delta/trajectory_{sp}.jsonl"):
        k += 1; T.append(len(a)); s = 0
        for t in a:
            d = json.loads(re.search(r"\{.*\}", t, re.S).group(0)); f, r, y = d["forward_m"], d["right_m"], d["yaw_deg"]
            u = math.hypot(f, r) / .3 + abs(y) / 20; U.append(u); s += u; F.append(f); R.append(r); Y.append(y)
            m, w = math.hypot(f, r) > 0, y != 0
            both += m and w; move += m and not w; rot += w and not m
            off += not all(abs(v / g - round(v / g)) < 1e-6 for v, g in ((f, .3), (r, .3), (y, 20)))
        per_demo.append(s)
    n[sp] = k
N = len(U)
print("demos", n, "turns", N, "mean turns", round(N / len(T), 3))
print("turn counts", {i: T.count(i) for i in sorted(set(T))})
print("units per turn mean", round(sum(U) / N, 2), "p50", q(U, .5), "p99", q(U, .99), "max", round(max(U), 2), "| per demo mean", round(sum(per_demo) / len(per_demo), 2), "max", round(max(per_demo), 2))
for nm, v in (("forward_m", F), ("right_m", R), ("yaw_deg", Y)): print(nm, "p1", q(v, .01), "p50", q(v, .5), "p99", q(v, .99), "min", min(v), "max", max(v))
print("share both %.1f move only %.1f turn only %.1f off grid %.1f" % tuple(100 * x / N for x in (both, move, rot, off)))
W = [len(t.split("```")[0].split()) for sp in ("train", "val") for a in turns(f"{D}/lf_json_delta_think/trajectory_{sp}.jsonl") for t in a]
print("think words turns", len(W), "mean", round(sum(W) / len(W), 1), "p1", q(W, .01), "p99", q(W, .99), "min", min(W), "max", max(W))
