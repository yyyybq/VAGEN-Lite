"""Stage 5 (PREREG_v1) summary printer: reads the numbers.json written by stage5_collect.py and prints every
number the stage-5 report uses (EASI-8, action sets, screened 674, probe, P0, McNemar, held-out r, groups, seconds)."""
import json, sys
num = json.load(open(sys.argv[1]))
B = ["vsi_bench", "mmsi_bench", "mindcube_tiny", "viewspatial", "site", "blink", "3dsrbench", "embspatial"]
models = ["q38base", "c_nfp_1000", "c_nfp_2000", "c_nfp_3441", "c_nonfp_1000", "c_nonfp_2000", "c_nonfp_3441"]


def easi_score(m, b):
    if b == "site":
        return num["site"].get(m, {}).get("site_caa")
    e = num["easi"].get(m, {}).get(b)
    if not e:
        return None
    sc = e["scores"]
    return list(sc.values())[0] if sc else None


print("## EASI-8 (scores as EASI reports them, 4 dp)")
print("| model | " + " | ".join(B) + " | EASI-8 mean | site_image | site_video |")
for m in models:
    vals = [easi_score(m, b) for b in B]
    mean = sum(vals) / len(vals) if all(v is not None for v in vals) else None
    s = num["site"].get(m, {})
    print(f"| {m} | " + " | ".join("—" if v is None else f"{v:.4f}" for v in vals) + f" | {mean if mean is None else round(mean, 4)} | {s.get('site_image_caa')} | {s.get('site_video_caa')} |")
print()
print("## EASI score keys + subScores per model/bench")
for m in models:
    for b in ["vsi_bench", "mmsi_bench", "mindcube_tiny", "viewspatial", "site_image", "site_video", "blink", "3dsrbench", "embspatial"]:
        e = num["easi"].get(m, {}).get(b)
        if e:
            print(m, b, "scores", e["scores"], "done", e.get("done_score"))
            print("   sub", json.dumps(e["subScores"], ensure_ascii=False))
print()
print("## site caa json")
for m in models:
    print(m, json.dumps(num["site"].get(m), ensure_ascii=False))
print()
print("## action sets: success (table) / rows / errors / recount; collision_rate; actions_over_dstar; entropy; by family; by band")
for m in models + ["c_nfp_3000", "c_nonfp_3000"]:
    for s in ("val", "test", "new59"):
        for var, d in num["sets"].get(m, {}).get(s, {}).items():
            t = d["table"]
            print(f"{var:18s} {s:6s} success={t.get('success')} rows={d['rows']} errors={d['errors_rows']} recount={round(d['success_recount'],4)} coll={t.get('collision_rate')} a/d*={t.get('actions_over_dstar')} entropy={t.get('entropy')} secs={(d['done'] or {}).get('seconds')}")
            print("      fam", json.dumps(t.get("success_by_family")), "band", json.dumps(t.get("success_by_band")), "ended", json.dumps(t.get("ended_by")), "fam_n", json.dumps(d["family_n"]))
print()
print("## screened 674", num["screened"]["sizes"])
for m in models + ["c_nfp_3000", "c_nonfp_3000"]:
    for var, d in num["screened"].get(m, {}).items():
        print(var, json.dumps(d))
print()
print("## probe")
for m in models + ["c_nfp_3000", "c_nonfp_3000"]:
    for kind, d in num["probe"].get(m, {}).items():
        a = d["all"]
        print(f"{m:14s} {kind:9s} acc={a['accuracy']:.4f} n={a['n']} unreadable={a['unreadable']:.4f} noncompliant={a['noncompliant']:.4f} strict={a['strict_accuracy']:.4f} chance={a['chance']:.4f} formats={json.dumps(a['formats'])} recount={d['accuracy_recount']:.4f} rows={d['rows']}")
        print("     qclass", json.dumps({k: (v['n'], round(v['accuracy'], 4), round(v['unreadable'], 4)) for k, v in d["qclass"].items()}))
        print("     qtype ", json.dumps({k: (v['n'], round(v['accuracy'], 4), round(v['unreadable'], 4)) for k, v in d["qtype"].items()}))
print()
print("## P0")
for m in models:
    d = num["p0"].get(m)
    if not d:
        continue
    print(m, "meta.questions", d["meta"].get("questions"), "requests", d["meta"].get("requests"), "seconds", d["meta"].get("seconds"))
    for fam, blk in d["families"].items():
        a = blk["all"]
        print(f"  {fam}: acc={a['accuracy']['mean']:.4f} ci={a['accuracy']['ci95']} circ={a['circular_accuracy']['mean']:.4f} chance={a['chance']} circ_chance={a['circular_chance']} mra={a['mra']['mean']:.4f}")
        print("    official", json.dumps({k: (v['metric'], v['score']) for k, v in blk["official"].items()}, ensure_ascii=False))
        print("    by_bench", json.dumps({k: (v['questions'], round(v['accuracy'], 4), v['circular_accuracy']) for k, v in blk["by_benchmark"].items()}, ensure_ascii=False))
        print("    by_group", json.dumps({k: (v['questions'], None if v['accuracy'] is None else round(v['accuracy'], 4), v['circular_accuracy'], None if v['mra'] is None else round(v['mra'], 4)) for k, v in blk["by_group"].items()}, ensure_ascii=False))
print()
print("## paired (McNemar exact)")
for k, v in num["paired"].items():
    print(k, json.dumps(v))
print()
print("## heldout summary keys / r")
for st, s in num["heldout"].items():
    print(st, {k: s.get(k) for k in s if k not in ("per_source", "sources", "rows")})
print("## groups")
for st, g in num["groups"].items():
    print(st, json.dumps({k: v for k, v in g.items() if k not in ("meta", "env")}, ensure_ascii=False)[:1500])
print()
print("## timing (seconds) per QA job")
for m in models:
    print(m, json.dumps(num["timing"].get(m)))
