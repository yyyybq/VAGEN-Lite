"""Stage 5 (PREREG_v1) read-only number collection for the C line.  Reads result files of the base run and of the
C line's eval folders, writes OUT/numbers.json.  No model is run; nothing under q38/runs is written."""
import glob
import json
import math
import os
import sys
from pathlib import Path

R = Path("/mnt/umm/users/yinbaiqiao/q38/runs/q38-base-zs")
E = Path("/mnt/umm/users/yinbaiqiao/q38/s4/evals")
OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
SCREENED = {
    "val": Path("/mnt/umm/users/yinbaiqiao/VAGEN-Lite-data/exps/matrix_inputs_20261029/eval_val_v2_screened/tasks.jsonl"),
    "test": Path("/mnt/umm/users/yinbaiqiao/VAGEN-Lite-data/exps/matrix_inputs_20261029/eval_test_v2_screened/tasks.jsonl"),
}
BENCHES = ["vsi_bench", "mmsi_bench", "mindcube_tiny", "viewspatial", "site_image", "site_video", "blink", "3dsrbench", "embspatial"]

# model folders: name -> (sets root, set-name prefix, qa root, model folder name)
MODELS = {
    "q38base": dict(sets=R / "sets", pre="q38bz", qa=R / "qa"),
}
for arm in ("nfp", "nonfp"):
    for step in (1000, 2000, 3441):
        tr = E / f"full_c_{arm}_{step}"
        MODELS[f"c_{arm}_{step}"] = dict(sets=tr / "sets", pre=f"c4f_c_{arm}_{step}", qa=tr / "qa")
    tr = E / f"quick_c_{arm}_3000"
    MODELS[f"c_{arm}_3000"] = dict(sets=tr / "sets", pre=f"c4q_c_{arm}_3000", qa=tr / "qa", quick=True)


def jload(p):
    with open(p) as f:
        return json.load(f)


def rows(p):
    out = []
    with open(p) as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def mcnemar(a, b):
    """a, b: dict id -> bool (same keys).  Exact two-sided binomial p on the discordant pairs."""
    keys = sorted(set(a) & set(b))
    n01 = sum(1 for k in keys if a[k] and not b[k])  # a right, b wrong
    n10 = sum(1 for k in keys if b[k] and not a[k])
    n = n01 + n10
    if n == 0:
        p = 1.0
    else:
        k = min(n01, n10)
        tail = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
        p = min(1.0, 2 * tail)
    return {"paired": len(keys), "a_only": n01, "b_only": n10, "both": sum(1 for k in keys if a[k] and b[k]),
            "neither": sum(1 for k in keys if not a[k] and not b[k]), "p_exact": p}


num = {"easi": {}, "site": {}, "sets": {}, "screened": {}, "probe": {}, "p0": {}, "paired": {}, "heldout": {}, "groups": {}, "timing": {}}

# ---- EASI ---------------------------------------------------------------------------------------------------------
for name, m in MODELS.items():
    if m.get("quick"):
        continue
    d = {}
    for b in BENCHES:
        p = m["qa"] / b / name / "easi_results.json"
        if p.exists():
            e = jload(p)
            d[b] = {"scores": e["scores"], "subScores": e["subScores"]}
            dj = m["qa"] / b / name / "done.json"
            if dj.exists():
                d[b]["done_score"] = jload(dj).get("score")
        else:
            d[b] = None
    num["easi"][name] = d
    sp = OUT / "site" / f"{name}.json"
    if sp.exists():
        num["site"][name] = jload(sp)

# ---- action sets ----------------------------------------------------------------------------------------------------
screened_ids = {k: {r["task_id"] for r in rows(v)} for k, v in SCREENED.items()}
num["screened"]["sizes"] = {k: len(v) for k, v in screened_ids.items()}
per_task = {}  # (model, set) -> {task_id: success}
for name, m in MODELS.items():
    d = {}
    for s in ("val", "test", "new59"):
        sname = {"val": "eval_val_v2", "test": "eval_test_v2", "new59": "eval_test_v2_screened_new59"}[s]
        sdir = m["sets"] / f"{m['pre']}_{sname}"
        if not sdir.exists():
            continue
        tj = sdir / "table.json"
        tab = jload(tj) if tj.exists() else {}
        d[s] = {}
        for variant in (name, name + "_t08"):
            mdir = sdir / variant
            if not mdir.exists():
                continue
            rs = rows(mdir / "results.jsonl")
            succ = {r["task_id"]: bool(r.get("success")) for r in rs}
            per_task[(variant, s)] = succ
            t = tab.get(variant, {})
            fam = {}
            for r in rs:
                fam.setdefault(r["task_type"], []).append(bool(r.get("success")))
            d[s][variant] = {
                "table": t, "rows": len(rs), "errors_rows": sum(1 for r in rs if r.get("error")),
                "success_recount": sum(succ.values()) / len(succ) if succ else None,
                "done": jload(mdir / "done.json") if (mdir / "done.json").exists() else None,
                "family_n": {k: len(v) for k, v in fam.items()},
            }
    num["sets"][name] = d
    # screened 674 = val screened 382 (from val) + test screened 292 (from test ∩ screened + new59)
    sc = {}
    for variant in (name, name + "_t08"):
        v = per_task.get((variant, "val"))
        t = per_task.get((variant, "test"))
        n59 = per_task.get((variant, "new59"))
        if v is None or t is None or n59 is None:
            continue
        vs = {k: x for k, x in v.items() if k in screened_ids["val"]}
        ts = {k: x for k, x in t.items() if k in screened_ids["test"]}
        ts.update({k: x for k, x in n59.items() if k in screened_ids["test"]})
        n59_in = sum(1 for k in n59 if k in screened_ids["test"])
        sc[variant] = {"val_screened": {"n": len(vs), "success": sum(vs.values()) / len(vs) if vs else None},
                       "test_screened": {"n": len(ts), "success": sum(ts.values()) / len(ts) if ts else None, "from_test": len(ts) - n59_in, "from_new59": n59_in},
                       "all_674": {"n": len(vs) + len(ts), "success": (sum(vs.values()) + sum(ts.values())) / (len(vs) + len(ts)) if vs and ts else None}}
    num["screened"][name] = sc

# ---- probe ----------------------------------------------------------------------------------------------------------
probe_rows = {}
for name, m in MODELS.items():
    d = {}
    for kind in ("probe", "probe1024"):
        pdir = m["qa"] / kind / name
        if not pdir.exists():
            continue
        done = jload(pdir / "done.json") if (pdir / "done.json").exists() else None
        full = jload(pdir / f"{name}.json")
        rs = rows(pdir / f"{name}.jsonl")
        probe_rows[(name, kind)] = {r["sample_id"]: bool(r["correct"]) for r in rs}
        d[kind] = {"done": done, "all": full["all"], "qclass": full["qclass"],
                   "qtype": {k: {kk: v[kk] for kk in ("n", "accuracy", "unreadable", "chance")} for k, v in full["qtype"].items()},
                   "rows": len(rs), "accuracy_recount": sum(r["correct"] for r in rs) / len(rs),
                   "truncated_like": sum(1 for r in rs if r.get("parsed") is None) / len(rs),
                   "llm_kwargs": full.get("llm_kwargs"), "chat_template_kwargs": full.get("chat_template_kwargs"),
                   "load_seconds": full.get("load_seconds"), "answer_seconds": full.get("answer_seconds")}
    num["probe"][name] = d

# ---- P0 -------------------------------------------------------------------------------------------------------------
for name, m in MODELS.items():
    pdir = m["qa"] / "p0" / name
    if not (pdir / "summary.json").exists():
        continue
    s = jload(pdir / "summary.json")
    d = {"meta": s.get("meta"), "families": {}}
    for fam, blk in s["summary"].items():
        d["families"][fam] = {
            "all": blk["all"],
            "official": {k: {kk: v.get(kk) for kk in ("metric", "score", "ci95", "n", "questions")} for k, v in blk["official"].items()},
            "by_benchmark": {k: {"questions": v["questions"], "accuracy": v["accuracy"]["mean"], "chance": v["chance"],
                                 "circular_accuracy": (v.get("circular_accuracy") or {}).get("mean")} for k, v in blk["by_benchmark"].items()},
            "by_group": {k: {"questions": v["questions"], "accuracy": (v.get("accuracy") or {}).get("mean"),
                             "circular_accuracy": (v.get("circular_accuracy") or {}).get("mean"), "mra": (v.get("mra") or {}).get("mean"),
                             "chance": v.get("chance")} for k, v in blk["by_group"].items()},
        }
    num["p0"][name] = d

# ---- paired tests ---------------------------------------------------------------------------------------------------
pairs = [("c_nfp_3441", "q38base"), ("c_nonfp_3441", "q38base"), ("c_nfp_3441", "c_nonfp_3441")]
for a, b in pairs:
    for s in ("val", "test", "new59"):
        for suf in ("", "_t08"):
            ka, kb = (a + suf, s), (b + suf, s)
            if ka in per_task and kb in per_task:
                num["paired"][f"{a}{suf} vs {b}{suf} / {s}"] = mcnemar(per_task[ka], per_task[kb])
    for kind in ("probe", "probe1024"):
        if (a, kind) in probe_rows and (b, kind) in probe_rows:
            num["paired"][f"{a} vs {b} / {kind}"] = mcnemar(probe_rows[(a, kind)], probe_rows[(b, kind)])

# ---- held-out + groups (already seen; recorded for completeness) --------------------------------------------------
for step in (1000, 2000, 3441):
    p = E / f"heldout_c_nfp_{step}" / "summary.json"
    if p.exists():
        num["heldout"][str(step)] = jload(p)
    g = E / f"groups_c_nfp_{step}_c7ef2309" / "groups.json"
    if g.exists():
        num["groups"][str(step)] = jload(g)

# ---- timing -----------------------------------------------------------------------------------------------------
for name, m in MODELS.items():
    t = {}
    for kind in BENCHES + ["p0", "probe", "probe1024"]:
        dj = m["qa"] / kind / name / "done.json"
        if dj.exists():
            dd = jload(dj)
            t[kind] = {k: dd.get(k) for k in ("seconds", "limit") if k in dd}
            if isinstance(dd.get("meta"), dict):
                t[kind]["seconds"] = dd["meta"].get("seconds")
    num["timing"][name] = t

with open(OUT / "numbers.json", "w") as f:
    json.dump(num, f, ensure_ascii=False, indent=1, default=str)
print("written", OUT / "numbers.json", os.path.getsize(OUT / "numbers.json"))
