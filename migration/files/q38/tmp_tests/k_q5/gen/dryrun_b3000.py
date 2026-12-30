"""Read-only dry run of train_chain for a k_b3000 draft plan (the Q5 comparator, b3000 GRPO V4 on 27B).

Copied from q38/tmp_tests/h_c0plan / k_mainrl dryrun_rl.py (the main line's dry run, 244 lines), with these additions:
the sco job names (prefix kept, no other line's prefix), the endpoint against the LR horizon and the epochs of the
3,000-task pool, the evaluate job list (50 / 100 / 150 only), and a check that the shared main-line set folders were
not touched.  No sco call (submit / status / delete / describe refused or stubbed; pick_pool -> "zoetrope").

    cd <archive copy>; PYTHONPATH=.:verl python -B dryrun_b3000.py PLAN OUT [--z1 DIR]

The plan is copied with "tr" moved to OUT/tr, so nothing is written next to the real plan: rl_config really runs
training_prep rl-config (into OUT/tr/rl_<run>), each ppo.yaml goes through vagen.q38.contract; the rl step runs one poll
of Chain._ppo_runs with sco stubbed; the guards run on smoke Z1's trainer logs; evaluate and watch_checkpoints run
with a fake checkpoint and captured jobs (c.eval_jobs captured, c.tables stubbed: nothing is written into the sets).
"""
import json, os, subprocess, sys
from pathlib import Path

plan_path, out = Path(sys.argv[1]), Path(sys.argv[2])
z1 = Path(sys.argv[sys.argv.index("--z1") + 1]) if "--z1" in sys.argv else Path(
    "/mnt/umm/users/yinbaiqiao/q38/runs/q38-smoke-27b-z1")
QPY = "/mnt/umm/users/yinbaiqiao/q38/envs/verl/bin/python"
plan = json.loads(plan_path.read_text())
real_tr = Path(plan["tr"])
assert not (real_tr / "progress.json").exists(), "a progress.json exists: the chain ran there"
assert not (out / "tr").exists(), f"{out}/tr exists: give a fresh OUT"
plan = dict(plan, tr=str(out / "tr"))
(out / "tr").mkdir(parents=True)


def snapshot():
    """Names and mtimes of every entry of the shared set folders (one level) and of their table files."""
    snap = {}
    for d in list(plan["eval_sets"].values()) + list((plan["eval"].get("extra_sets") or {}).values()):
        d = Path(d)
        snap[str(d)] = (d.stat().st_mtime_ns, sorted((p.name, p.stat().st_mtime_ns) for p in d.iterdir()))
    return snap


sets_before = snapshot()

from data_gen.interiorgs_v10 import train_chain as TC, job_sco

calls = []


def refuse(*a, **k):
    raise RuntimeError("dryrun: sco call refused")


job_sco.submit = job_sco.describe = job_sco.status = job_sco.delete = refuse
job_sco.pick_pool = lambda: (calls.append(("pick_pool",)), "zoetrope")[1]
TC.job_machines = lambda job_id: ["10.0.0.1"]


class StopSim(Exception):
    pass


def no_sleep(s):
    raise StopSim(f"sleep {s}")


c = TC.Chain(dict(plan), sleep=no_sleep)
c.save = lambda: None
ok = []


def step(name, fn, show=True):
    try:
        r = fn()
        print(f"[ok]   {name}" + (f": {r}" if (r is not None and show) else ""))
        ok.append(True)
        return r
    except Exception as exc:
        print(f"[FAIL] {name}: {type(exc).__name__}: {exc}")
        ok.append(False)


def need(cond, msg):
    if not cond:
        raise AssertionError(msg)


print("ROOT", TC.ROOT, "| job_sco.WORKTREE", job_sco.WORKTREE, "| plan commit", plan["commit"],
      "| endpoint_race_fix", plan.get("endpoint_race_fix"))
print("priority (VAGEN_LITE_JOB_PRIORITY)", os.environ.get("VAGEN_LITE_JOB_PRIORITY") or "UNSET -> HIGHEST")
for s in TC.STEPS:
    kind = ("skip: eval_only" if plan.get("eval_only") and s not in TC.EVAL_ONLY_STEPS else
            "skip: sft_only" if plan.get("sft_only") and s in TC.RL_STEPS else
            "skip: rl_start_model" if plan.get("rl_start_model") and s in TC.SFT_STEPS else "runs")
    print(f"  step {s:11s} {kind}")


def check_code():
    from vagen.models.model_types import check
    check(plan["model_type"], plan["model"]); check(plan["model_type"], plan["rl_start_model"])
    if not (TC.ROOT / ".git").exists():
        return f"model types ok; git part skipped ({TC.ROOT} is an archive copy, plan commit {plan['commit']})"
    c.check_code()
    return "ok"


step("check_code", check_code)
step("job_env", c.job_env)
os.environ.update(c.job_env())
step("eval_cards", c.eval_cards)
step("sft_model (RL start)", c.sft_model)
runs = c.rl_runs()
step("rl_runs (chain defaults filled)", lambda: json.dumps({n: r["rl"] for n, r in runs.items()}, indent=1))
step("eval sets", lambda: {k: sum(1 for l in (v / "tasks.jsonl").read_text().splitlines() if l.strip())
                           for k, v in {**c.eval_sets(), **{k: Path(v) for k, v in plan["eval"]["extra_sets"].items()}}.items()})
step("job_pool per run (auto -> pick_pool stub)", lambda: {n: c.job_pool(n) for n in runs})
step("stop_invalid_rule", c.stop_invalid_rule)
step("final_update per run", lambda: {n: c.final_update(n) for n in runs})

# ---- rl_config: the real command (training_prep rl-config) into OUT/tr, then the contract on each ppo.yaml
step("rl_config (real training_prep rl-config)", c.rl_config, show=False)
for name, run in runs.items():
    def chk(run=run, name=name):
        rep = json.loads((run["rl_dir"] / "rl_config_report.json").read_text())
        q = rep.get("q38") or {}
        res = subprocess.run([QPY, "-B", "-m", "vagen.q38.contract", "--config", str(run["rl_dir"] / "ppo.yaml"),
                              "--endpoint", str(plan["endpoint"])], capture_output=True, text=True,
                             env=dict(os.environ, PYTHONPATH=f"{TC.ROOT}/verl:{TC.ROOT}"))
        line = [l for l in (res.stdout + res.stderr).splitlines() if "[q38 contract]" in l]
        if res.returncode != 0:
            raise RuntimeError(f"contract exit {res.returncode}: {(res.stdout + res.stderr)[-800:]}")
        return json.dumps({"stack": rep.get("stack"), "standard": rep.get("standard"), "seed": rep.get("seed"),
                           "format_example": rep.get("format_example"), "group_filter": rep.get("group_filter"),
                           "reward_preset": rep.get("reward_preset"), "train": rep.get("train"), "val": rep.get("val"),
                           "sft_overlap": rep.get("sft_overlap"), "depth_flagged_in_train": rep.get("depth_flagged_in_train"),
                           "hf_export": q.get("hf_export"), "layout_file": (q.get("layout") or {}).get("file"),
                           "layout_sha": (q.get("layout") or {}).get("sha256"),
                           "run_keys_over_recipe": q.get("run_keys_over_recipe"), "contract": line[-1] if line else None})
    step(f"rl_config report + contract: {name}", chk)

    def horizon(run=run):
        rep = json.loads((run["rl_dir"] / "rl_config_report.json").read_text())
        q = rep.get("q38") or {}
        ep, hz, spe, te = int(plan["endpoint"]), q.get("lr_horizon"), q.get("steps_per_epoch"), q.get("total_epochs")
        need(hz is not None and spe is not None and te is not None, f"q38 block lacks horizon / epochs: {q.keys()}")
        need(ep <= int(hz), f"endpoint {ep} > LR horizon {hz}")
        need(int(spe) * int(te) >= ep, f"{te} epochs x {spe} steps < endpoint {ep}")
        return {"endpoint": ep, "lr_horizon": hz, "steps_per_epoch": spe, "total_epochs": te,
                "second_epoch_starts_at_update": int(spe) + 1}
    step(f"endpoint vs LR horizon and epochs: {name}", horizon)
    step(f"eval options of {name}", lambda run=run: c.run_eval_options(plan["eval"]["options"], run))

# ---- rl step: one poll of _ppo_runs with sco stubbed (renderer first, then its trainer)
subs, status_calls, deleted = [], [], []
stopping = {"on": False}


def fake_submit(run, job_dir="job"):
    rec = run / job_dir / "submission.json"
    if rec.exists():
        return json.loads(rec.read_text())["job_id"]
    jid = f"pt-dryrun{len(subs):02d}"
    rec.write_text(json.dumps({"utc": TC.now(), "job_id": jid}))
    prepared = json.loads((run / job_dir / "prepared.json").read_text())
    name = f"{os.environ.get('VAGEN_LITE_JOB_PREFIX') or 'interiorgs-v10'}-{prepared['mode_args'][0]}-{run.name}".replace(
        "_", "-")[-60:]
    subs.append((str(run.name), job_dir, jid, prepared, name))
    if job_dir == "job_renderer":
        (run / "renderer_endpoint.txt").write_text("http://10.0.0.1:8000/render\n")
    return jid


def fake_status(run, job_dir="job"):
    jid = json.loads((run / job_dir / "submission.json").read_text())["job_id"]
    status_calls.append((run.name, job_dir))
    st = "SUCCEEDED" if stopping["on"] else "RUNNING"
    return {"job_id": jid, "state": st, "finished": st in job_sco.FINISHED, "create_time": None, "start_time": None}


def fake_delete(run, job_dir="job"):
    deleted.append((run.name, job_dir))


job_sco.submit, job_sco.status, job_sco.delete = fake_submit, fake_status, fake_delete
c.repack = lambda *a, **k: None  # renderer_repack: looks at the pools (sco); off in the dry run


def sim_rl():
    try:
        c._ppo_runs("rl", int(plan["endpoint"]))
    except StopSim:
        pass
    return None


def sim_rl_wrapped():
    orig = c.sleep

    def sl(s):
        stopping["on"] = True
        raise StopSim(s)
    c.sleep = sl
    try:
        sim_rl()
    finally:
        c.sleep = orig
    lines = [f"{r} {j} {jid} {p['gpus']} cards pool {p['pool']} {p['mode_args']} name {nm}" for r, j, jid, p, nm in subs]
    return "\n    " + "\n    ".join(lines) + f"\n    deleted at the end (finally block): {deleted}"


step("rl step: one poll (submission order)", sim_rl_wrapped)
for name, run in runs.items():
    for j in ("job_renderer", "job_rl"):
        lp = run["run_dir"] / j / "launch.sh"
        step(f"launch.sh {name}/{j}", lambda lp=lp: lp.read_text().strip() if lp.is_file() else (_ for _ in ()).throw(
            FileNotFoundError(lp)))

# ---- the guards on smoke Z1's trainer logs (27B, V4, 10 updates): metrics found, nothing fires
logs = sorted((z1 / "logs").glob("rl-*.log"))
texts = [p.read_text(errors="ignore") for p in logs]
for name, run in runs.items():
    g = run["rl"].get("guards") or {}

    def guards(g=g):
        found = {}
        for key in ("actor/kl_loss", "transition/invalid_action_rate/mean", "episode/success_rate",
                    "filter/keep/filled", "filter/step/gen_s_2step_mean", "actor/entropy", "timing_s/step"):
            found[key] = sum(1 for t in texts for line in t.splitlines()
                             if TC._UPDATE_LINE.search(line) and (key + ":") in line)
        return json.dumps({"z1_logs": len(logs), "update_lines_with": found,
                           "guard_reason": TC.guard_reason("\n".join(texts), g),
                           "host_mem_reason": TC.host_mem_reason(z1 / "logs", g),
                           "host_mem_peak": TC.host_mem_peak(z1 / "logs"),
                           "gen_slow_reason": TC.gen_slow_reason(texts, g),
                           "gen_wait_series": TC.gen_wait_series(texts),
                           "rl_progress": {k: v for k, v in TC.rl_progress("\n".join(texts)).items() if k != "val_success"}})
    step(f"guards on Z1 logs ({name}: {sorted(g)})", guards)
    break
first = next(iter(runs))
lowered = dict(runs[first]["rl"]["guards"], host_mem_max_gb=900, kl_max=1e-4)
step("guards fire when lowered (host_mem 900, kl 1e-4)",
     lambda: [TC.host_mem_reason(z1 / "logs", lowered), TC.guard_reason("\n".join(texts), lowered)])
# the OPEN guard options (not in the draft): what they would do on Z1's 10 updates
for label, extra in (("keep_fill 1.0 @ 50 (rw_g; needs 50 updates: Z1 has 10)", {"keep_fill_min": 1.0, "keep_fill_at": 50}),
                     ("keep_fill 1.0 @ 10 (to see it read)", {"keep_fill_min": 1.0, "keep_fill_at": 10}),
                     ("entropy 0.3 x 5 (辛)", {"entropy_max": 0.3, "entropy_window": 5}),
                     ("entropy 0.01 x 5 (lowered, must fire)", {"entropy_max": 0.01, "entropy_window": 5})):
    step(f"OPEN guard option on Z1 logs: {label}",
         lambda extra=extra: TC.guard_reason("\n".join(texts), dict(runs[first]["rl"]["guards"], **extra)))
step("block_stats on Z1 rollout_data (block 5)",
     lambda: json.dumps(TC.block_stats(z1 / "rollout_data", "\n".join(texts), block=5))[:900])

# ---- stop_invalid: a saved checkpoint 50 gets the evaluate step's job (2 cards, val, the run's options)
d = runs[first]["run_dir"]
hf = d / "checkpoints" / "global_step_50" / "actor" / "huggingface"
hf.mkdir(parents=True, exist_ok=True)
(hf / "config.json").write_text('{"model_type": "qwen3_5"}')
(d / "checkpoints" / "latest_checkpointed_iteration.txt").write_text("50")
n0 = len(subs)
step("watch_checkpoints (stop_invalid) at update 50",
     lambda: (c.watch_checkpoints({first: runs[first]}, {}), [s[:3] + (s[3]["gpus"], s[3]["mode_args"], s[4]) for s in subs[n0:]])[1])

# ---- evaluate: every run's checkpoints 50..150 on val / test, new59 variant, captured
captured = {}
c.eval_jobs = lambda st, jobs: captured.__setitem__(st, jobs)
c.tables = lambda: None
step("evaluate (jobs captured)", c.evaluate)
ev = captured.get("evaluate", {})
by_set = {}
for k in ev:
    by_set[k.split("__")[0]] = by_set.get(k.split("__")[0], 0) + 1
print(f"  evaluate jobs: {len(ev)} {by_set}")
for n, j in sorted(ev.items()):
    print(f"    {n}: set {Path(j[0]).name}, result {j[1]}, model {j[2]}, options {list(j[4])}, "
          f"done.json there now: {(Path(j[0]) / j[1] / 'done.json').exists()}")


def eval_list():
    want = {f"{s}__{first}_{u:03d}" for s in ("val", "test", "new59") for u in (50, 100, 150)}
    got = set(ev)
    extra = got - want
    need(want <= got, f"missing {sorted(want - got)}")
    need(all(x.startswith("new59__sft_") for x in extra), f"unexpected {sorted(extra)}")
    need(all((Path(ev[x][0]) / ev[x][1] / "done.json").exists() for x in extra), "a start result is not done")
    need(not any((Path(ev[x][0]) / ev[x][1]).exists() for x in want), "a result folder of this run exists already")
    return f"{len(want)} new results (3 sets x 50 / 100 / 150, no 160); extra {sorted(extra)} (done.json there: skipped)"


step("evaluate list: 50 / 100 / 150 only, names unused", eval_list)


def eval_prepare():
    n, j = sorted(ev.items())[0]
    run = out / "jobs" / "eval_runs" / n
    launch = job_sco.prepare(run, c.eval_cards(), ["eval", str(j[0]), j[1], str(j[2]), j[3] or "-", *j[4]],
                             pool=c.job_pool(cards=c.eval_cards()))
    return launch.read_text().strip()


step("one evaluate job (prepare only, into OUT/jobs)", eval_prepare)


def names():
    prefix = plan["job_prefix"]
    all_names = [nm for *_, nm in subs] + [f"{prefix}-eval-{k}".replace("_", "-")[-60:] for k in ev]
    bad = [nm for nm in all_names if not nm.startswith(prefix + "-")]
    need(not bad, f"names cut or wrong: {bad[:3]}")
    others = ["q38-b16", "q38-bz", "q38-c0", "q38-c0a", "q38-c0e", "q38-c0e2", "q38-mxc", "q38-mxcr", "q38-mxd",
              "q38-mxdn", "q38-mxe2", "q38-rl", "q38-mxrc", "q38-mxrcr", "q38-mxrd", "q38-mxrdn", "q38-tc", "q38-tg",
              "q38-pt", "q38-p8", "bq", "pear"]
    clash = [nm for nm in all_names for p in others if p != prefix and nm.startswith(p + "-")]
    need(not clash, f"names another line would count: {clash[:3]}")
    return f"{len(all_names)} names, longest {max(map(len, all_names))} chars: {max(all_names, key=len)}"


step("sco job names (prefix kept, no other line's prefix)", names)
step("rl_extend (no extend rule)", lambda: (c.extend_runs(), plan.get("extend_to")))
step("retain off", lambda: plan.get("retain") is None or (_ for _ in ()).throw(ValueError(plan.get("retain"))))
step("nothing written next to the real plan", lambda: (not real_tr.exists()) or (_ for _ in ()).throw(
    ValueError(f"{real_tr} exists")))
step("shared set folders untouched (names and mtimes)", lambda: (snapshot() == sets_before) or (_ for _ in ()).throw(
    ValueError("a set folder changed")))
print("sco calls refused or stubbed: pick_pool", sum(1 for x in calls if x[0] == "pick_pool"), "| submit", len(subs),
      "| status", len(status_calls), "| delete", len(deleted))
print("RESULT", "all ok" if all(ok) else f"{ok.count(False)} failed")
