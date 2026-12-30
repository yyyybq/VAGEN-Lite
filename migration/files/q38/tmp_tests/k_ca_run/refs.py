"""Read only: which plan / settings / launch files name the candidate weight folders (file names only)."""
import os, re, sys, time
Q = "/mnt/umm/users/yinbaiqiao/q38"
pats = {"z1": "q38-smoke-27b-z1/checkpoints", "tcspz": "rl_run_q38tcspz/checkpoints", "e2": "lf_q38mxe2/model", "casmoke": "q38-ca-smoke/sft/lf_q38cad/model"}
t0 = time.time(); hits = {k: [] for k in pats}; n = 0
def look(p):
    global n
    try:
        if os.path.getsize(p) > 3e6: return
        s = open(p, errors="ignore").read()
    except OSError: return
    n += 1
    for k, v in pats.items():
        if v in s: hits[k].append(p[len(Q) + 1:])
def walk(d, depth, ext):
    try: es = list(os.scandir(d))
    except OSError: return
    for e in es:
        if time.time() - t0 > 40: return
        if e.is_dir(follow_symlinks=False):
            if depth and e.name not in ("frames", "images", "logs", "eval_runs", "rollout_data", "checkpoints", "model", "sets", "__pycache__", "wandb"): walk(e.path, depth - 1, ext)
        elif e.name.endswith(ext): look(e.path)
walk(Q + "/tmp_tests", 3, (".json", ".sh", ".py", ".yaml"))
walk(Q + "/runs", 3, ("plan.json", ".yaml", "submission.json", "pick_decision.json"))
print("files read", n, "seconds %.0f" % (time.time() - t0))
for k, v in hits.items(): print(k, len(v)); [print("   ", x) for x in v[:14]]
