"""Checks of one RL run of the continuous-action groups after its start (PREREG_Q38 v2.6 section 4.9; adapted from
k_s0b's recipe_ok and first_update_s0b.py).  Read-only; opens no evaluation file and prints no success rate.
    $VPY -I -B ca_started.py PLAN.json [DRY_TR]     DRY_TR: the dry run's tr folder (generated files compared as text)
Exit 0 all ok, 2 something not written yet, 1 a problem."""
import glob, json, os, re, sys
import yaml
plan = json.load(open(sys.argv[1])); dry = sys.argv[2] if len(sys.argv) > 2 else None
tr = plan["tr"]; run = os.path.basename(glob.glob(f"{tr}/rl_run_*")[0])[7:]; rd = f"{tr}/rl_run_{run}"; gd = f"{tr}/rl_{run}"
fmt = plan["rl"]["format_example"] if isinstance(plan["rl"], dict) else None
fmt = fmt or yaml.safe_load(open(f"{gd}/val_env.yaml"))["envs"][0]["config"]["prompt_format_example"]
want_len = {"json_delta": 4096, "json_delta_think": 7168}[fmt]
probs, notes, wait = [], [], []
g = lambda d, *ks: g((d or {}).get(ks[0]), *ks[1:]) if ks else d
def recipe(d, tag):
    kw = g(d, "filter", "filter_kwargs") or {}
    for name, got, want in (("filter", g(d, "filter", "name"), "mixed_outcome"), ("filter on", g(d, "filter", "enable"), True),
            ("target_groups", kw.get("target_groups"), 12), ("ppo_epochs", g(d, "actor_rollout_ref", "actor", "ppo_epochs"), 1),
            ("adv", g(d, "algorithm", "adv_estimator"), "grpo"), ("seed", g(d, "data", "seed"), 20261019),
            ("start", g(d, "actor_rollout_ref", "model", "path"), plan["rl_start_model"]),
            ("train_files", g(d, "data", "train_files"), f"{gd}/train_env.yaml"), ("epochs", g(d, "trainer", "total_epochs"), 7),
            ("steps", g(d, "trainer", "total_training_steps"), 700), ("resume", g(d, "trainer", "resume_from_path") or None, None),
            ("max_response_length", g(d, "data", "max_response_length"), want_len),
            ("allow_override", g(d, "vagen", "contract", "allow_override"), [])):
        if got != want: probs.append(f"{tag}: {name} {got!r}, not {want!r}")
    if any(k in kw for k in ("std_threshold", "std_floor", "rows")): probs.append(f"{tag}: V4 filter keys {sorted(kw)}")
recipe(yaml.safe_load(open(f"{gd}/ppo.yaml")), "ppo.yaml")
for n in ("train_env.yaml", "val_env.yaml"):
    c = yaml.safe_load(open(f"{gd}/{n}"))["envs"][0]["config"]
    if c.get("enable_potential_shaping_reward") is not False or "progress_version" in c: probs.append(f"{n}: progress reward not off")
    if c.get("prompt_format_example") != fmt: probs.append(f"{n}: format {c.get('prompt_format_example')!r}")
if dry:
    for n in ("ppo.yaml", "train_env.yaml", "val_env.yaml", "train.jsonl", "val.jsonl"):
        a, b = open(f"{gd}/{n}").read(), open(f"{dry}/rl_{run}/{n}").read().replace(dry, tr)
        if a != b: probs.append(f"{n}: not the dry run's text")
cc, ec = f"{rd}/contract_check.json", f"{rd}/effective_config.yaml"
if os.path.isfile(cc) and os.path.isfile(ec):
    c = json.load(open(cc))
    bad = {k: c.get(k) for k, w in (("passed", True), ("overridden", []), ("violations", []), ("allow_override", []), ("endpoint", 160)) if c.get(k) != w}
    if bad: probs.append(f"contract_check {bad}")
    recipe(yaml.safe_load(open(ec)), "effective_config")
else: wait.append("contract_check / effective_config")
NUM = r"(?:np\.float64\()?(-?[0-9][0-9.eE+-]*)"
SHOW = re.compile(r"(filter/[A-Za-z0-9_/]+|transition/invalid_action_rate/mean|actor/entropy|perf/max_memory_allocated_gb|timing_s/(?:step|gen|update_actor|old_log_prob)|response_length/(?:mean|max)|global_seqlen/max|vagen/gen/length_stops|vagen/env/termination/(?:success|env_done|max_turns|response_budget|obs_overflow|env_error)|vagen/gen/num_preempted):" + NUM)
per = {}
for f in sorted(glob.glob(f"{rd}/logs/rl-*.log")):
    for line in open(f, errors="replace"):
        m = re.search(r"step:(\d+) - ", line)
        if m and int(m.group(1)) >= 1: per.setdefault(int(m.group(1)), {}).update({k: float(v) for k, v in SHOW.findall(line)})
if not per: wait.append("first update")
for s in sorted(per)[:3] + sorted(per)[3:][-2:]:
    if not any(k.startswith("filter/") for k in per[s]): probs.append(f"update {s}: no filter/ quantity")
    notes.append(f"update {s}: " + json.dumps({k: round(v, 4) for k, v in sorted(per[s].items())}))
print(run, fmt, "PROBLEMS " + json.dumps(probs, ensure_ascii=False) if probs else "ALL OK so far", "| not written yet: " + ", ".join(wait) if wait else "")
print("\n".join("  " + n for n in notes))
sys.exit(1 if probs else 2 if wait else 0)
