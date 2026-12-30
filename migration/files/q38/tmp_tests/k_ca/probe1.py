import json, collections, sys
S = "/mnt/umm/users/yinbaiqiao/models_runs/sft_v10_newformat_20261024/"
fam = collections.Counter(); bp = collections.Counter(); n = 0; keys = None; split = collections.Counter(); bpk = None; dst = collections.Counter()
for line in open(S + "rows.jsonl"):
    r = json.loads(line); n += 1
    if keys is None:
        keys = {k: (type(v).__name__, len(v) if hasattr(v, "__len__") else v) for k, v in r.items()}
    fam[r.get("task_type")] += 1; split[r.get("split")] += 1
    if r.get("blocked_plan"):
        bp[r.get("split")] += 1; bpk = bpk or sorted(r["blocked_plan"])
print("rows", n); print("keys", json.dumps(keys)[:2500]); print("fam", dict(fam)); print("split", dict(split)); print("blocked", dict(bp), bpk)
sp = collections.Counter(); bi = collections.Counter(); ids = set(); rk = None
for line in open(S + "sft_trajectories.jsonl"):
    r = json.loads(line); sp[r["split"]] += 1; bi[(r["split"], bool(r.get("blocked_insert")))] += 1; rk = rk or sorted(r)
print("traj", dict(sp), {str(k): v for k, v in bi.items()}); print("traj keys", rk)
