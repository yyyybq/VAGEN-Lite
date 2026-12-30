"""k_ca check 2 (task book section 5): the same trajectory in the old and in the new format, in the env itself.

demos: sft_trajectories of C0, 60 per family (every one with a blocked turn left out of the strict part, counted apart)
evals: result files of an old eval; every episode is replayed in the old format and compared with the record
       (success, turns), then the episodes without a collision, without an unreadable answer and without a success in
       the middle of a turn are replayed as JSON.
Usage: equiv.py REPO OUT.json WORKERS (demos TRAJ ROWS N_PER_FAMILY | evals TASKS RESULTS)"""
import json, math, os, random, sys, collections
from multiprocessing import Pool

REPO, OUT, WORKERS = sys.argv[1], sys.argv[2], int(sys.argv[3])
sys.path.insert(0, REPO)
META = "/mnt/umm/users/yinbaiqiao/InteriorGS_meta"
YAML = REPO + "/data_gen/interiorgs_v10/configs/rl_env_v10_S0.yaml"
STEP = {"move_forward": (0.3, 0, 0), "move_backward": (-0.3, 0, 0), "move_right": (0, 0.3, 0), "move_left": (0, -0.3, 0),
        "turn_left": (0, 0, 20.0), "turn_right": (0, 0, -20.0)}


def make_env(path, fmt):
    import yaml
    from vagen.envs.active_spatial.env import ActiveSpatialEnv
    from vagen.envs.active_spatial.env_config import ActiveSpatialEnvConfig
    cfg = dict(yaml.safe_load(open(YAML))["envs"][0]["config"])
    cfg.update(jsonl_path=path, gs_root=META, render_backend=None, r1_legacy_success=False, prompt_format_example=fmt)
    env = ActiveSpatialEnv(ActiveSpatialEnvConfig(**{k: v for k, v in cfg.items() if k in ActiveSpatialEnvConfig.__dataclass_fields__}))

    def fake(**_k):
        env.last_image_std = 30.0; env.last_low_info_frame = False; env.consecutive_low_info_frame_count = 0
        return {"obs_str": "", "multi_modal_data": {}}
    env._render = fake
    return env


def play(env, i, answers):
    import numpy as np
    env.reset(seed=i)
    steps = []
    for a in answers:
        _, rew, done, info = env.step(a)
        tm = (info.get("metrics") or {}).get("turn_metrics") or {}
        steps.append(dict(pose=env.view_engine.get_pose().copy(), rew=float(rew), done=bool(done),
                          col=int(tm.get("collision_count", 0) or 0), n=int(info.get("env_step", 0)),
                          fmt=bool((info.get("metrics") or {}).get("turn_metrics", {}).get("action_is_valid", True)),
                          ok=bool(((info.get("metrics") or {}).get("traj_metrics") or {}).get("success"))))
        if done:
            break
    return steps


def names(answer):
    return [x for x in answer.split("<action>")[-1].split("</action>")[0].strip().split("|") if x.strip()]


def as_json(answer):
    acts = [a.strip().lower() for a in names(answer)]
    if not acts or any(a not in STEP for a in acts):
        return None
    if len(set(acts)) != 1:
        return "mixed"
    v = [len(acts) * c for c in STEP[acts[0]]]
    return '```json\n{"forward_m": %.6g, "right_m": %.6g, "yaw_deg": %.6g}\n```' % tuple(v)


def work(args):
    import numpy as np
    path, items = args
    try:
        old, new = make_env(path, "action_names"), make_env(path, "json_delta")
    except Exception as e:
        return [dict(err=repr(e))] * len(items)
    out = []
    for it in items:
        i, answers, rec = it["i"], it["answers"], it.get("rec")
        r = dict(tid=it["tid"], fam=it["fam"], tag=it.get("tag"))
        try:
            a = play(old, i, answers)
            r.update(ok_old=a[-1]["ok"], col_old=sum(s["col"] for s in a), turns=len(a), rew_old=sum(s["rew"] for s in a))
            if rec is not None:
                r["same_as_record"] = (r["ok_old"] == rec["success"] and len(a) == rec["turns"] and r["col_old"] == rec["collisions"])
            js = [as_json(x) for x in answers[:len(a)]]
            if any(j is None for j in js):
                r["why"] = "unreadable"
            elif any(j == "mixed" for j in js):
                r["why"] = "mixed turn"
            elif r["col_old"]:
                r["why"] = "collision"
            else:
                n_last = len(names(answers[len(a) - 1])); used = a[-1]["n"] - (a[-2]["n"] if len(a) > 1 else 0)
                if used < n_last:
                    r["why"] = "ended inside a turn"
                else:
                    b = play(new, i, js)
                    r["why"] = "compared"
                    r.update(ok_new=b[-1]["ok"], col_new=sum(s["col"] for s in b), turns_new=len(b), rew_new=sum(s["rew"] for s in b))
                    m = min(len(a), len(b))
                    r["dp"] = max(float(np.linalg.norm(a[k]["pose"][:3, 3] - b[k]["pose"][:3, 3])) for k in range(m))
                    r["dr"] = max(float(np.abs(a[k]["pose"][:3, :3] - b[k]["pose"][:3, :3]).max()) for k in range(m))
                    r["steps_same"] = all(a[k]["n"] == b[k]["n"] for k in range(m))
        except Exception as e:
            r["err"] = f"{type(e).__name__}: {e}"
        out.append(r)
    return out


def main():
    mode = sys.argv[4]
    items = []
    if mode == "demos":
        traj, rows, per = sys.argv[5], sys.argv[6], int(sys.argv[7])
        recs = [json.loads(l) for l in open(traj)]
        rng = random.Random(5); rng.shuffle(recs)
        cnt = collections.Counter(); pick = {}
        for r in recs:
            if cnt[r["task_type"]] < per:
                cnt[r["task_type"]] += 1; pick[r["source_task_id"]] = r
        lines = {}
        for l in open(rows):
            t = json.loads(l)
            if t["task_id"] in pick:
                lines[t["task_id"]] = t
        for tid, r in pick.items():
            items.append(dict(tid=tid, fam=r["task_type"], row=lines[tid], tag="blocked" if r.get("blocked_insert") else "plain",
                              answers=[c["content"] for c in r["conversations"] if c["role"] == "assistant"]))
    else:
        tasks = {}
        for l in open(sys.argv[5]):
            t = json.loads(l); tasks.setdefault(t["task_id"], t)
        for l in open(sys.argv[6]):
            r = json.loads(l)
            items.append(dict(tid=r["task_id"], fam=r["task_type"], row=tasks[r["task_id"]], answers=[t["answer"] for t in r["trajectory"]],
                              rec=dict(success=bool(r["success"]), turns=len(r["trajectory"]), collisions=int(r.get("collisions") or 0))))
    items.sort(key=lambda x: (x["row"]["scene_id"], x["tid"]))
    size = max(4, math.ceil(len(items) / (WORKERS * 4)))
    tmp = OUT + ".parts"; os.makedirs(tmp, exist_ok=True); jobs = []
    for k in range(0, len(items), size):
        part = items[k:k + size]; p = f"{tmp}/{k}.jsonl"
        with open(p, "w") as f:
            for j, it in enumerate(part):
                f.write(json.dumps(it.pop("row")) + "\n"); it["i"] = j
        jobs.append((p, part))
    with Pool(WORKERS) as pool:
        res = [x for part in pool.imap_unordered(work, jobs) for x in part]
    json.dump(res, open(OUT, "w"))
    C = collections.Counter
    print("episodes", len(res), "errors", sum("err" in r for r in res), C(r.get("err", "")[:120] for r in res if "err" in r).most_common(3))
    good = [r for r in res if "err" not in r]
    if any("same_as_record" in r for r in good):
        print("old-format replay = record:", sum(r["same_as_record"] for r in good), "of", len(good), "| success", sum(r["ok_old"] for r in good))
    print("old success by tag", C((r.get("tag"), r["ok_old"]) for r in good))
    print("why", C(r["why"] for r in good))
    c = [r for r in good if r["why"] == "compared"]
    print("compared", len(c), "max position diff m", max(r["dp"] for r in c), "max rotation entry diff", max(r["dr"] for r in c))
    print("same success", sum(r["ok_old"] == r["ok_new"] for r in c), "same turns", sum(r["turns"] == r["turns_new"] for r in c),
          "new collisions in", sum(r["col_new"] > 0 for r in c), "same step count", sum(r["steps_same"] for r in c),
          "same reward", sum(abs(r["rew_old"] - r["rew_new"]) < 1e-6 for r in c))
    for r in [r for r in c if r["ok_old"] != r["ok_new"] or r["dp"] > 1e-6 or abs(r["rew_old"] - r["rew_new"]) > 1e-6][:6]:
        print(r)


main()
