"""Start poses of every eval task and RL task: does the env's own collision check flag them (a turn in place would then be
blocked at once), and what does a pure turn do from there.  usage: starts.py REPO"""
import collections, json, sys
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, sys.argv[1])
Q = "/mnt/umm/users/yinbaiqiao/q38/runs/q38-main-rl/sets"
SETS = {"val": f"{Q}/q38rl_eval_val_v2/tasks.jsonl", "test": f"{Q}/q38rl_eval_test_v2/tasks.jsonl",
        "new59": f"{Q}/q38rl_eval_test_v2_screened_new59/tasks.jsonl", "rl_pool": sys.argv[2]}

def one(job):
    from vagen.envs.active_spatial.delta_action import run_delta
    from pathlib import Path
    from data_gen.interiorgs_v10.scene import load_scene
    scene, rows = job
    det = load_scene(Path("/mnt/umm/users/yinbaiqiao/InteriorGS_meta") / scene, scene, wall_model="thick").detector
    out = []
    for name, tid, c2w in rows:
        c2w = np.asarray(c2w, float)
        check = lambda position, previous: det.check_collision(position=position, previous_position=previous)
        p = c2w[:3, 3]
        hit = check(p.copy(), p.copy())
        turn = run_delta((0.0, 0.0, 40.0), c2w, 5.0, 12.0, 0.3, 20.0, check)
        out.append((name, tid, bool(hit.has_collision), turn.blocked is not None))
    return out

if __name__ == "__main__":
    by = collections.defaultdict(list)
    for name, f in SETS.items():
        for line in open(f):
            r = json.loads(line); r = r.get("item") or r
            by[r["scene_id"]].append((name, r["task_id"], r["init_camera"]["extrinsics"]))
    with Pool(4) as pool:
        res = [x for part in pool.imap_unordered(one, sorted(by.items())) for x in part]
    for name in SETS:
        m = [x for x in res if x[0] == name]
        print(name, "tasks", len(m), "start flagged", sum(x[2] for x in m), "turn in place blocked", sum(x[3] for x in m), [x[1] for x in m if x[2]][:3])
