"""Readings of the continuous-action groups (PREREG_Q38 v2.6 section 4.9).  Read-only on the runs; one JSON per call.
    cd $CA; $PY -B $K/ca_read.py selftest                       known old-format numbers only
    cd $CA; $PY -B $K/ca_read.py sft   cad|cat OUT.json         val per epoch, the picked epoch on 705 against C0 e5
    cd $CA; $PY -B $K/ca_read.py rl    cad|cat OUT.json         OPENS the group's RL: refuses unless its 9 evaluations are
                                                                done and v2.6 is on GitHub; CA-1 / CA-2 and report-only
    cd $CA; $PY -B $K/ca_read.py cross OUT.json                 thinking - continuous (both groups must be open already)
Rows: a row with "error" is a failure; ids must be the set's; success / d* as k_handoff1225/m12.py reads them.
"Passed through": failed episodes whose arcs (every <= 5 cm / 5 degrees, replayed with the env's collision check) held a
successful pose; the replay must end every turn where the evaluation said it did."""
import collections, glob, json, math, os, sys, time
from fractions import Fraction
from multiprocessing import Pool
Q = "/mnt/umm/users/yinbaiqiao/q38"; R = Q + "/runs"; K = Q + "/tmp_tests/k_ca_run"
SCENES = "/mnt/umm/users/yinbaiqiao/InteriorGS_meta"
MARK = "e3b5ee1987dba3d3af0edd5aea81216e3c152e3b"
SETS = {"val": ("eval_val_v2", 413), "test": ("eval_test_v2", 292), "new59": ("eval_test_v2_screened_new59", 59)}
NEW, OLD, C0 = R + "/q38-ca/sets/q38ca_", R + "/q38-main-rl/sets/q38rl_", R + "/q38-c0-sft/sets/q38c0_"
STEPS = (50, 100, 150)
KNOWN = {"c0": 310, "q38gbs0s1": None}

def need(c, m):
    if not c: raise SystemExit("REFUSE: " + m)
def tasks(k):
    rows = [json.loads(l) for l in open(NEW + SETS[k][0] + "/tasks.jsonl") if l.strip()]
    need(len({r["task_id"] for r in rows}) == SETS[k][1] == len(rows), k + " task count")
    return {r["task_id"]: r for r in rows}
T = {k: tasks(k) for k in SETS}
D = {t: r["difficulty"]["d_star"] for k in ("val", "test") for t, r in T[k].items()}
def folder(base, k, name): return base + SETS[k][0] + "/" + name
def load(base, k, name):
    d = folder(base, k, name)
    need(os.path.isfile(d + "/done.json"), d + " has no done.json")
    out = {}
    for line in open(d + "/results.jsonl"):
        r = json.loads(line); need("sample" not in r and r["task_id"] not in out, d + " sampled or doubled row"); out[r["task_id"]] = r
    need(set(out) == set(T[k]), d + " ids")
    return out
def both(base, name): return {**load(base, "val", name), **load(base, "test", name)}
def ok(r): return "error" not in r and bool(r.get("success"))
GROUPS = {"705": lambda t: True, "val": lambda t: t in T["val"], "test": lambda t: t in T["test"],
          "long": lambda t: D[t] > 5, "short": lambda t: D[t] <= 5}
def counts(rows): return {g: [sum(ok(r) for t, r in rows.items() if f(t)), sum(1 for t in rows if f(t))] for g, f in GROUPS.items()}
def mcnemar(b, c):
    n, k = b + c, min(b, c)
    return 1.0 if n == 0 else min(1.0, float(2 * Fraction(sum(math.comb(n, i) for i in range(k + 1)), 2 ** n)))
def pair(a, b, f=lambda t: True):
    ids = [t for t in a if f(t)]; need(set(a) == set(b), "pair ids")
    p = sum(ok(a[t]) and not ok(b[t]) for t in ids); m = sum(ok(b[t]) and not ok(a[t]) for t in ids)
    return {"left": sum(ok(a[t]) for t in ids), "right": sum(ok(b[t]) for t in ids), "n": len(ids), "gained": p, "lost": m,
            "points": round(100 * (p - m) / len(ids), 2), "p": round(mcnemar(p, m), 5)}
def pairs(a, b): return {g: pair(a, b, f) for g, f in GROUPS.items()}
def verdict(x): return "holds" if 100 * (x["gained"] - x["lost"]) >= 3 * x["n"] and x["p"] < 0.05 else "fails" if x["gained"] <= x["lost"] else "undecided"
def mean(x): return round(sum(x) / len(x), 3) if x else None
def off(v, s): return abs(v / s - round(v / s)) > 0.02
def profile(rows):
    """Old rows: a name = one unit.  New rows: units = the charge; both = a turn that asks to move and to turn."""
    ep = [r for r in rows.values() if "error" not in r]; turns = [t for r in ep for t in r["trajectory"]]; read = [t for t in turns if t.get("valid", True)]
    new = any("delta" in t for t in turns); u, mix, lat, trunc, hit = [], 0, 0, 0, 0
    for t in read:
        if new:
            d = t.get("delta")
            if d is None: continue
            f, r, y = d["requested"]; mv, tn = math.hypot(f, r) > 1e-9, abs(y) > 1e-9
            u.append(d["charged"]); trunc += d["truncated"]; lat += off(f, .3) or off(r, .3) or off(y, 20)
        else:
            a = t["actions"]; mv, tn = any(x.startswith("move") or x.startswith("strafe") for x in a), any("turn" in x for x in a); u.append(len(a))
        mix += mv and tn
    un = len(turns) - len(read)
    return {"episodes": len(ep), "errors": len(rows) - len(ep), "turns_per_episode": mean([len(r["trajectory"]) for r in ep]),
            "units_per_turn": mean(u), "units_per_episode": round(sum(u) / len(ep), 3), "turns_moving_and_turning": round(mix / max(1, len(u)), 4),
            "turns_off_the_lattice": round(lat / max(1, len(u)), 4), "turns_truncated": round(trunc / max(1, len(u)), 4),
            "unreadable_turns": un, "unreadable_share": round(un / max(1, len(turns)), 5), "collisions_per_episode": mean([r.get("collisions") or 0 for r in ep]),
            "answer_words_per_turn": mean([len(str(t.get("answer") or "").split()) for t in turns]),
            "end_reasons": dict(collections.Counter(r.get("end_reason") for r in ep))}
def _passed(job):
    scene_id, items = job
    import numpy as np
    from pathlib import Path
    from data_gen.interiorgs_v10.delta_demos import Judge, TURN_UNITS, EPISODE_UNITS
    from data_gen.interiorgs_v10.scene import load_scene
    from vagen.envs.active_spatial import target_visibility as TV
    from vagen.envs.active_spatial.delta_action import displaced
    sc = load_scene(Path(SCENES) / scene_id, scene_id, wall_model="thick"); occ = TV.OccluderSet.from_detector(sc.detector); out = []
    for task, row in items:
        j = Judge(task, sc.detector, occ); pose = np.asarray(task["init_camera"]["extrinsics"], float); used, seen, bad = 0.0, False, 0
        for t in row["trajectory"]:
            d = t.get("delta")
            if d is None: continue
            run = j.run(tuple(d["requested"]), pose, TURN_UNITS, EPISODE_UNITS - used)
            bad += max(abs(a - b) for a, b in zip(run.executed, d["executed"])) > 1e-4
            seen = seen or any(j.success(displaced(pose, v)) for v in run.path[:-1])
            pose = displaced(pose, run.executed); used += run.charged
        out.append((task["task_id"], seen, bad, j.success(pose)))
    return out
def passed(rows, k_sets):
    by = collections.defaultdict(list)
    for k in k_sets:
        for t, task in T[k].items():
            if "error" not in rows[t]: by[task["scene_id"]].append((task, rows[t]))
    with Pool(4) as pool: got = [x for part in pool.imap_unordered(_passed, sorted(by.items())) for x in part]
    fail = {t: s for t, s, _, _ in got if not ok(rows[t])}
    return {"failed": len(fail), "failed_but_passed_through": sum(fail.values()), "success_if_counted": sum(ok(r) for r in rows.values()) + sum(fail.values()),
            "replay_disagrees_turns": sum(b for _, _, b, _ in got), "replay_disagrees_success": sum(e != ok(rows[t]) for t, _, _, e in got)}
def save(p, d):
    need(not os.path.exists(p), p + " exists"); d["read_utc"] = time.strftime("%FT%TZ", time.gmtime()); json.dump(d, open(p, "w"), indent=1); print(json.dumps(d, indent=1))
def picked(g):
    v = {}
    for d in sorted(glob.glob(folder(NEW, "val", "sft_q38%s_e*" % g))):
        n = os.path.basename(d); e = int(n.rsplit("_e", 1)[1].split("_")[0])
        if n.endswith("_e%d" % e) and os.path.isfile(d + "/done.json"):
            rows = load(NEW, "val", n); p = profile(rows); v[e] = {"solved": sum(map(ok, rows.values())), "of": 413, "unreadable_share": p["unreadable_share"], "profile": p}
    good = [e for e in v if v[e]["unreadable_share"] <= 0.01]
    return v, (min(good, key=lambda e: (-v[e]["solved"], e)) if good else None)
def main():
    m = sys.argv[1]
    if m == "selftest":
        c0 = both(C0, "sft_q38c0_e5"); a = both(OLD, "q38gbs0s1_150"); c = counts(c0); need(c["705"] == [310, 705] and c["val"] == [184, 413], "C0 e5 counts %s" % c)
        need(counts(a)["long"] == [95, 277], "q38gbs0s1 long"); print(json.dumps({"c0": c, "gbs0s1": counts(a), "pair": pairs(a, c0)["705"], "profile_c0": profile(c0), "profile_gbs0s1": profile(a)}, indent=1)); return
    if m == "smoke":  # REFUSES the formal sets: a val folder of the smoke
        d = sys.argv[2]; need("/q38-ca-smoke/" in d, "smoke folders only"); rows = {json.loads(l)["task_id"]: json.loads(l) for l in open(d + "/results.jsonl")}
        out = {"solved": sum(map(ok, rows.values())), "of": len(rows), "profile": profile(rows)}
        if set(rows) == set(T["val"]): out["passed"] = passed(rows, ("val",))
        print(json.dumps(out, indent=1)); return
    if m == "sft":
        g, p = sys.argv[2:4]; v, e = picked(g); need(e is not None, "no epoch"); need(len(v) == 10, "epochs read: %s" % sorted(v))
        rows = both(NEW, "sft_q38%s_e%d" % (g, e)); c0 = both(C0, "sft_q38c0_e5")
        save(p, {"group": g, "val_by_epoch": v, "picked": e, "counts": counts(rows), "vs_c0_e5": pairs(rows, c0), "profile": profile(rows), "profile_c0_e5": profile(c0), "passed": passed(rows, ("val", "test"))}); return
    if m == "rl":
        g, p = sys.argv[2:4]; run = "q38%ss0s1" % g; need(MARK in open(K + "/prereg_pushed.txt").read(), "v2.6 push mark")
        miss = [(k, s) for k in SETS for s in STEPS if not os.path.isfile(folder(NEW, k, "%s_%03d" % (run, s)) + "/done.json")]; need(not miss, "not done: %s" % miss)
        _, e = picked(g); sft = both(NEW, "sft_q38%s_e%d" % (g, e)); c0 = both(C0, "sft_q38c0_e5"); rl = {s: both(NEW, "%s_%03d" % (run, s)) for s in STEPS}
        x = pairs(rl[150], sft); an = {n: {s: both(OLD, "q38gbs0%s_%03d" % (n, s)) for s in STEPS} for n in ("s1", "s2", "s3")}
        save(p, {"group": g, "sft_epoch": e, "CA": {"verdict": verdict(x["705"]), "test_only": verdict(x["test"]), **x},
                 "counts": {s: counts(r) for s, r in rl.items()}, "sft_counts": counts(sft), "new59": {s: sum(map(ok, load(NEW, "new59", "%s_%03d" % (run, s)).values())) for s in STEPS},
                 "vs_sft": {s: pairs(r, sft)["705"] for s, r in rl.items()}, "vs_c0_e5": pairs(rl[150], c0),
                 "vs_sparse_same_seed": {s: pairs(r, an["s1"][s]) for s, r in rl.items()}, "sparse_counts": {n: {s: counts(r) for s, r in d.items()} for n, d in an.items()},
                 "profile": {"sft": profile(sft), "rl": {s: profile(r) for s, r in rl.items()}, "sparse_s1_150": profile(an["s1"][150])},
                 "passed": {"sft": passed(sft, ("val", "test")), "rl150": passed(rl[150], ("val", "test"))}}); return
    if m == "cross":
        for g in ("cad", "cat"): need(glob.glob(K + "/read/rl_%s*.json" % g), "rl %s not opened yet" % g)
        e = {g: picked(g)[1] for g in ("cad", "cat")}
        save(sys.argv[2], {"sft": pairs(both(NEW, "sft_q38cat_e%d" % e["cat"]), both(NEW, "sft_q38cad_e%d" % e["cad"])),
                           "rl": {s: pairs(both(NEW, "q38cats0s1_%03d" % s), both(NEW, "q38cads0s1_%03d" % s)) for s in STEPS}}); return
    raise SystemExit(__doc__)
if __name__ == "__main__": main()
