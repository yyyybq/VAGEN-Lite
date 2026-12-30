"""State of every job and chain of the continuous-action line (states, ids, progress only; no job record is printed).
python -B status_ca.py [--sig]    (cwd = the ca tree)   --sig: only the parts whose change matters"""
import json, os, re, sys, time
from pathlib import Path
from data_gen.interiorgs_v10 import job_sco
Q = Path("/mnt/umm/users/yinbaiqiao/q38")
sig = "--sig" in sys.argv
def state(sub):
    try: j = json.loads(sub.read_text())["job_id"]
    except Exception: return "?", "?"
    for _ in range(3):
        s = job_sco.describe(j).get("state")
        if s != "NOT_FOUND": break
        time.sleep(5)
    return j, s
def chains():
    out = {}
    for p in os.listdir("/proc"):
        if p.isdigit():
            try: a = open(f"/proc/{p}/cmdline", "rb").read().decode(errors="replace").split("\0")
            except OSError: continue
            if any("relaunch_hi" in x for x in a):
                for x in a:
                    if x.endswith("/plan.json"): out[x[:-10]] = p
    return out
if not sig: print(time.strftime("%FT%TZ", time.gmtime()))
for r in ("ca_trial_20261228c", "ca_demos_20261228c"):
    for sub in (Q / "sft" / r / "job").glob("submission.json"):
        if (Q / "sft" / r / "release.json").exists() and sig: print(r, "release.json"); continue
        print("render", r, *state(sub), "release.json" if (Q / "sft" / r / "release.json").exists() else "")
live = chains()
roots = [p for b in (Q / "runs/q38-ca-smoke", Q / "runs/q38-ca") for p in sorted(b.glob("*")) if (p / "plan.json").exists()]
for tr in roots:
    st = json.loads((tr / "progress.json").read_text()) if (tr / "progress.json").exists() else {}
    steps = {k: v.get("status") for k, v in (st.get("steps") or {}).items() if isinstance(v, dict)}
    now = [k for k, v in steps.items() if v not in ("done", None)]
    print("chain", tr.parent.name + "/" + tr.name, "alive" if str(tr) in live else "ENDED", "at", ",".join(f"{k}:{steps[k]}" for k in now) or "-")
    for sub in sorted([*tr.glob("*/job*/submission.json"), *tr.glob("*/*/job*/submission.json")]):
        rel = str(sub.parent.relative_to(tr))
        res = None
        print("   ", rel, *state(sub))
    for run in tr.glob("rl_run_*"):
        ups = [int(m) for f in (run / "logs").glob("rl-*.log") for m in re.findall(r"step:(\d+) - ", f.read_text(errors="ignore"))]
        if ups: print("   ", run.name, "update", (max(ups) // 50 * 50 if sig else max(ups)))
    ck = sorted(p.name for p in tr.glob("lf_*/model/checkpoint-*"))
    if ck: print("    checkpoints", len(ck), ck[-1])
