"""Read-only dry run of train_chain for a plan (train_chain at 17c6894a has no dryrun subcommand).

Builds Chain(plan) and calls its steps with every sco call refused, save() kept in memory, eval_jobs captured
and fake epoch checkpoints / scores; writes nothing but OUT (launch scripts made by job_sco.prepare, no submit).

    python -B dryrun_chain.py PLAN OUT
"""
import json, os, shlex, sys
from pathlib import Path

plan_path, out = Path(sys.argv[1]), Path(sys.argv[2])
plan = json.loads(plan_path.read_text())
from data_gen.interiorgs_v10 import train_chain as TC, job_sco

def refuse(*a, **k):
    raise RuntimeError("dryrun: sco call refused")
job_sco.submit = job_sco.describe = job_sco.status = job_sco.delete = job_sco.pick_pool = refuse

tr = Path(plan["tr"])
assert not (tr / "progress.json").exists(), "a progress.json exists: the chain ran here"
c = TC.Chain(dict(plan), sleep=refuse)
c.save = lambda: None
ok = []
def step(name, fn):
    try:
        r = fn()
        print(f"[ok]   {name}" + (f": {r}" if r is not None else ""))
        ok.append(True)
        return r
    except Exception as exc:
        print(f"[FAIL] {name}: {type(exc).__name__}: {exc}")
        ok.append(False)

print("ROOT", TC.ROOT, "| job_sco.WORKTREE", job_sco.WORKTREE)
print("priority (VAGEN_LITE_JOB_PRIORITY)", os.environ.get("VAGEN_LITE_JOB_PRIORITY") or "UNSET -> HIGHEST")
for s in TC.STEPS:
    kind = ("skip: eval_only" if plan.get("eval_only") and s not in TC.EVAL_ONLY_STEPS else
            "skip: sft_only" if plan.get("sft_only") and s in TC.RL_STEPS else
            "skip: rl_start_model" if plan.get("rl_start_model") and s in TC.SFT_STEPS else "runs")
    print(f"  step {s:11s} {kind}")
step("check_code", c.check_code)
step("job_env", c.job_env)
step("eval_cards", c.eval_cards)
step("lf_given", c.lf_given)
step("render", c.render)
step("sft_data", c.sft_data)
step("check_lf_dir", lambda: {g: c.check_lf_dir(g) for g in c.sft_groups()})
step("q38_sft.json", lambda: {g: json.loads((c.lf_dir(g) / "q38_sft.json").read_text()) for g in c.sft_groups()})
step("eval sets", lambda: {k: (sum(1 for l in (v / "tasks.jsonl").read_text().splitlines() if l.strip()),
                               sorted(p.name for p in v.iterdir() if p.is_dir())) for k, v in
                           {**c.eval_sets(), **{k: Path(v) for k, v in ((plan.get("eval") or {}).get("extra_sets") or {}).items()}}.items()})
step("sft_format_example", c.sft_format_example)
step("job_pool", c.job_pool)
step("model folder exists", lambda: {g: (c.lf_dir(g) / "model").exists() for g in c.sft_groups()})

# the sft step as Chain.sft does it, up to job_sco.prepare (into OUT, not TR); the submit name as job_sco.submit builds it
os.environ.update(c.job_env())
def sft_prepare():
    res = {}
    for g in c.sft_groups():
        run = out / "jobs" / (f"sft_{g}" if g else "sft")
        launch = job_sco.prepare(run, 8, ["sft", str(c.lf_dir(g))], pool=c.job_pool())
        prefix = os.environ.get("VAGEN_LITE_JOB_PREFIX") or "interiorgs-v10"
        tr_run = c.tr / (f"sft_{g}" if g else "sft")
        res[g] = {"launch.sh": launch.read_text().strip(), "prepared": json.loads((run / "job" / "prepared.json").read_text()),
                  "job_name (in TR)": f"{prefix}-sft-{tr_run.name}".replace("_", "-")[-60:]}
    return json.dumps(res, indent=1)
step("sft job (prepare only)", sft_prepare)

# fake epoch checkpoints: 154 optimizer steps an epoch (9802 / 64, rounded up)
fake = {}
for g in c.sft_groups():
    fake[str((c.lf_dir(g) / "model").resolve())] = [(k, c.lf_dir(g) / "model" / f"checkpoint-{154 * k}") for k in range(1, 11)]
TC.epoch_checkpoints = lambda d: fake.get(str(Path(d).resolve()), [])
captured = {}
c.eval_jobs = lambda st, jobs: captured.__setitem__(st, jobs)
c.tables = lambda: None
step("sft_eval", c.sft_eval)
jobs = captured.get("sft_eval", {})
print(f"  sft_eval jobs: {len(jobs)}")
for n, j in sorted(jobs.items())[:3] + sorted(jobs.items())[-1:]:
    print(f"    {n}: set {j[0].name}, result {j[1]}, model {j[2]}, format {j[3]}, options {list(j[4])}")
# fake val scores: e8 and e9 tie at the top (the tie must go to e8)
scores = {f"sft_{g}_e{k}": v for g in c.sft_groups() for k, v in zip(range(1, 11), [0.30, 0.33, 0.35, 0.36, 0.40, 0.41, 0.39, 0.42, 0.42, 0.41])}
TC.unreadable_share = lambda d: 0.02 if Path(d).name.endswith("_e8") else 0.0
TC.success_rate = lambda d: scores.get(Path(d).name)
step("pick_sft (fake scores, e8 = e9 = 0.42, e8 with 2% unreadable: e9 must win)", lambda: c.state["steps"]["pick_sft"].get("decision") if c.pick_sft() is None else None)
step("evaluate", c.evaluate)
ev = captured.get("evaluate", {})
print(f"  evaluate jobs: {len(ev)}")
for n, j in sorted(ev.items()):
    print(f"    {n}: set {j[0].name}, result {j[1]}, model {j[2]}, options {list(j[4])}")
def eval_prepare():
    n, j = sorted(jobs.items())[0]
    run = out / "jobs" / "eval_runs" / n
    launch = job_sco.prepare(run, c.eval_cards(), ["eval", str(j[0]), j[1], str(j[2]), j[3] or "-", *j[4]], pool=c.job_pool(cards=c.eval_cards()))
    prefix = os.environ.get("VAGEN_LITE_JOB_PREFIX") or "interiorgs-v10"
    return json.dumps({"launch.sh": launch.read_text().strip(), "prepared": json.loads((run / "job" / "prepared.json").read_text()),
                       "job_name": f"{prefix}-eval-{n}".replace("_", "-")[-60:]}, indent=1)
step("one eval job (prepare only)", eval_prepare)
step("retain off", lambda: plan.get("retain") is None or (_ for _ in ()).throw(ValueError(f"retain {plan.get('retain')}")))
step("no progress.json written", lambda: (not (tr / "progress.json").exists()) or (_ for _ in ()).throw(ValueError("written")))
print("RESULT", "all ok" if all(ok) else f"{ok.count(False)} failed")
