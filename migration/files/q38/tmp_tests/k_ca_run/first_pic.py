"""first_pic.py DEMOS : the first picture of each new demo against the start picture C0's records use for the same task (same start pose)."""
import json, os, sys
import numpy as np
from PIL import Image
D = sys.argv[1]; SRC = "/mnt/umm/users/yinbaiqiao/models_runs/sft_v10_newformat_20261024"
def rd(p): return [json.loads(l) for l in open(p)]
new = {}
for f in rd(D + "/frames.jsonl"):
    p = "%s/frames/plain/%s__c0.png" % (D, f["task_id"])
    if os.path.exists(p): new[f["task_id"]] = p
print("new first pictures", len(new)); print("source folder", sorted(os.listdir(SRC))[:20])
old = {}
for f in rd(SRC + "/frames.jsonl"):
    t = f.get("task_id")
    if t in new and t not in old:
        for c in ("%s/frames/plain/%s__s0.png" % (SRC, t),):
            if os.path.exists(c): old[t] = c; break
print("matched", len(old))
if not old: print("example source frame row keys", sorted(rd(SRC + "/frames.jsonl")[0])); print(sorted(os.listdir(SRC + "/frames"))[:3])
d = [float(np.abs(np.asarray(Image.open(new[t]).convert("RGB"), float) - np.asarray(Image.open(old[t]).convert("RGB"), float)).mean()) for t in old]
if d: print("mean abs pixel difference (0-255): median %.3f max %.3f; identical %d of %d" % (np.median(d), max(d), sum(x == 0 for x in d), len(d)))
s = [np.asarray(Image.open(p).convert("RGB"), float) for p in list(new.values())]
print("picture sizes", {a.shape for a in s}, "darkest mean %.1f, flattest std %.1f" % (min(a.mean() for a in s), min(a.std() for a in s)))
