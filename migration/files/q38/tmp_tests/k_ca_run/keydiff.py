"""Every differing key between the sparse anchor s1 (plan, ppo.yaml, train/val env) and one dry run of ours.
python -B keydiff.py DRY_TR RUNKEY PLAN"""
import json, sys, hashlib
from pathlib import Path
import yaml
Q = "/mnt/umm/users/yinbaiqiao/q38"
A = Path(f"{Q}/runs/q38-gbs-rl/s20261019"); B = Path(sys.argv[1]); key = sys.argv[2]
def flat(d, p=""):
    if isinstance(d, dict) and d:
        for k, v in d.items(): yield from flat(v, f"{p}{k}.")
    elif isinstance(d, list) and any(isinstance(x, (dict, list)) for x in d):
        for i, v in enumerate(d): yield from flat(v, f"{p}{i}.")
    else: yield p[:-1], d
def cmp(name, a, b):
    a, b = dict(flat(a)), dict(flat(b)); ks = [k for k in dict.fromkeys([*a, *b]) if a.get(k, "<absent>") != b.get(k, "<absent>")]
    print(f"== {name}: {len(a)} / {len(b)} keys, {len(ks)} differ")
    for k in ks: print("  ", k, "|", str(a.get(k, "<absent>"))[-110:], "->", str(b.get(k, "<absent>"))[-110:])
pa, pb = json.load(open(A / "plan.json")), json.load(open(sys.argv[3]))
for p in (pa, pb):
    p["rl_runs"] = {"RUN": v for v in p["rl_runs"].values()}; p.pop("note", None)
cmp("plan", pa, pb)
ra, rb = A / "rl_q38gbs0s1", B / f"rl_{key}"
for f in ("ppo.yaml", "train_env.yaml", "val_env.yaml"):
    if (ra / f).is_file(): cmp(f, yaml.safe_load(open(ra / f)), yaml.safe_load(open(rb / f)))
    else: print("no", ra / f)
for f in ("train.jsonl", "val.jsonl"):
    print(f, "same bytes" if hashlib.sha256((ra/f).read_bytes()).digest() == hashlib.sha256((rb/f).read_bytes()).digest() else "DIFFER")
