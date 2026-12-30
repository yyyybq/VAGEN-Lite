import sys, json, collections
sys.path.insert(0, sys.argv[1]); T=sys.argv[2]
import numpy as np
from pathlib import Path
from data_gen.interiorgs_v10.scene import load_scene
from vagen.envs.active_spatial import target_visibility as TV
src="/mnt/umm/users/yinbaiqiao/models_runs/sft_v10_newformat_20261024/rows.jsonl"
rows={}
want={json.loads(l)["task_id"]:json.loads(l) for l in open(T+"/plans.jsonl")}
desc=collections.defaultdict(collections.Counter); types=collections.defaultdict(collections.Counter)
import re
for l in open(src):
    r=json.loads(l)
    types[r["task_type"]][r["target_region"]["type"]+"|"+str(r["target_region"]["params"].get("relation"))]+=1
    if r["task_id"] in want: rows[r["task_id"]]=r
for k,v in types.items(): print(k,dict(v))
seen=set()
def short(x):
    if isinstance(x,dict): return {k:short(v) for k,v in x.items()}
    if isinstance(x,float): return round(x,3)
    if isinstance(x,(list,tuple)): return [short(v) for v in x][:6]
    return x
for tid,r in rows.items():
    f=r["task_type"]
    if f in seen: continue
    seen.add(f)
    sc=load_scene(Path("/mnt/umm/users/yinbaiqiao/InteriorGS_meta")/r["scene_id"],r["scene_id"],wall_model="thick")
    occ=TV.OccluderSet.from_detector(sc.detector)
    p=want[tid]; m=TV.score_with_visibility(r,np.array(p["start"]),occ)
    print("=====",f); print(r["task_description"]); 
    print("objs",[ {k:(short(v)) for k,v in o.items()} for o in r["target_object"]["objects"]][:2])
    print("params",json.dumps(short(r["target_region"]["params"]))[:500])
    m=dict(m); m.pop("shaping_components",None)
    print(json.dumps(short(m),default=str)[:2300])
