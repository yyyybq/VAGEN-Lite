"""Plans of the continuous-coordinate runs (user 2026-12-28; task book docs/q38/cont_action_20261228): written from the two
reference plans (C0's SFT plan, the sparse anchor's s20261019 RL plan), so every differing key is one named here.
    python -I -B mk_plans.py smoke|sft|rl [--start GROUP=CHECKPOINT ...]     -> K/plans/<name>/plan.json (never overwrites)
"""
import copy, json, sys
from pathlib import Path

Q = "/mnt/umm/users/yinbaiqiao/q38"
K = f"{Q}/tmp_tests/k_ca_run"
R = f"{Q}/runs"
COMMIT = "a859e444"
C0 = json.load(open(f"{R}/q38-c0-sft/plan.json"))
GBS = json.load(open(f"{Q}/tmp_tests/k_s0b/plans_final/s20261019/plan.json"))
FMT = {"cad": "json_delta", "cat": "json_delta_think"}
SETS = {k: f"{R}/q38-ca/sets/q38ca_eval_{v}" for k, v in
        {"val": "val_v2", "test": "test_v2", "new59": "test_v2_screened_new59", "accept": "accept_reserve200"}.items()}
SMOKE_SETS = {"val": f"{R}/q38-ca-smoke/sets/q38cas_eval_val_v2", "mini": f"{R}/q38-ca-smoke/sets/q38cas_eval_val_mini20"}


def opts(fmt, *more):
    return [*more, "--format-example", fmt, "--gpu-memory-utilization", "0.9"]


def guards(g):
    """The sparse anchor's guards with the entropy one read as a rise over the mean of updates 1-3 (task book 7.2)."""
    g = dict(g)
    assert g.pop("entropy_max") == 0.3 and g["entropy_window"] == 5
    g["entropy_rise_max"] = 0.3
    return g


def rl_plan(group, tr, start, key, name, prefix, sets, sft_dir, note):
    p = copy.deepcopy(GBS)
    fmt = FMT[group]
    p.update(tr=tr, commit=COMMIT, rl_start_model=start, job_prefix=prefix, rl_name=name, sft_dir=sft_dir,
             sft_groups={f"q38{group}": "trajectory_train.jsonl"}, sft_lf_dirs={f"q38{group}": sft_dir}, note=note,
             eval_sets={"val": sets["val"], "test": sets["test"]})
    p["eval"]["options"] = opts(fmt)
    p["eval"]["extra_sets"] = {"new59": sets["new59"]}
    p["eval"]["variants"][0]["options"] = opts(fmt)
    p["rl"]["format_example"] = fmt
    p["rl"]["guards"] = guards(p["rl"]["guards"])
    (old, spec), = p["rl_runs"].items()
    spec["rl"]["guards"] = guards(spec["rl"]["guards"])
    p["rl_runs"] = {key: spec}
    return p


def sft_plan(group, tr, lf, epochs, prefix, note):
    p = copy.deepcopy(C0)
    fmt = FMT[group]
    p.update(tr=tr, commit=COMMIT, sft_dir=lf, sft_epochs=epochs, sft_groups={f"q38{group}": "trajectory_train.jsonl"},
             sft_lf_dirs={f"q38{group}": lf}, job_prefix=prefix, pool="h800", retries=2, startup_retries_separate=True,
             record_nodes=True, sft_pick_max_unreadable=0.01, note=note)
    p["eval_sets"] = {"val": SETS["val"], "test": SETS["test"]}
    p["sft_eval_sets"] = ["val"]
    p["eval"]["options"] = opts(fmt)
    p["eval"]["extra_sets"] = {"accept": SETS["accept"], "new59": SETS["new59"]}
    p["eval"]["variants"] = [
        {"suffix": "", "sets": ["test", "new59"], "options": opts(fmt), "models": ["sft_pick"]},
        {"suffix": "_s4", "sets": ["accept"], "models": ["sft_pick"],
         "options": opts(fmt, "--samples", "4", "--temperature", "0.8", "--top-p", "0.92", "--entropy")}]
    return p


def put(name, plan):
    f = Path(K) / "plans" / name / "plan.json"
    f.parent.mkdir(parents=True, exist_ok=False)
    f.write_text(json.dumps(plan, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", f, "tr", plan["tr"])


what = sys.argv[1]
if what == "smoke":
    S = f"{R}/q38-ca-smoke"
    base = C0["model"]
    put("smoke_base", {"tr": f"{S}/base", "sft_dir": f"{S}/base/sft_unused", "commit": COMMIT, "eval_only": True,
                       "model_type": C0["model_type"], "model": base, "job_prefix": "q38-cas", "pool": "h800",
                       "eval_cards": 2, "max_eval_jobs": 8, "retries": 2, "suspended_grace_min": 10,
                       "eval_sets": {"val": SMOKE_SETS["val"]},
                       "eval": {"models": {f"{g}base": {"model": base, "options": opts(f)} for g, f in FMT.items()}},
                       "note": "smoke: the untrained 27B on val 413 in both JSON formats (task book 8, step 3)"})
    p = sft_plan("cad", f"{S}/sft", f"{S}/sft/lf_q38cad", 1, "q38-cas",
                 "smoke: 143 trial demos (stand-in pictures), 1 epoch, the SFT chain under the cci image; the weights mean nothing")
    p["eval_sets"] = {"val": SMOKE_SETS["mini"]}
    p["eval"]["extra_sets"] = {}
    p["eval"]["variants"] = []
    p["sft_pick_max_unreadable"] = 1.0
    put("smoke_sft", p)
    for g in FMT:
        T4 = f"{Q}/tmp_tests/k_ca/trial4_203510/lf_{FMT[g]}"
        put(f"smoke_rl_{g}", rl_plan(g, f"{S}/rl_{g}", base, f"q38{g}smoke", f"q38_{g}_smoke", "q38-cas",
                                     {**SETS, "val": SMOKE_SETS["val"]}, T4,
                                     "smoke: from the untrained 27B, stopped after 5 updates by stop_smoke.py (no checkpoint is saved before 50)"))
elif what == "sft":
    for g in FMT:
        put(f"sft_{g}", sft_plan(g, f"{R}/q38-ca/sft_{g}", f"{R}/q38-ca/sft_{g}/lf_q38{g}", 10, f"q38-{g}",
                                 f"formal SFT, {FMT[g]} (user 2026-12-28; task book 6-8): C0's recipe on the new demos"))
elif what == "rl":
    for a in sys.argv[3:]:
        g, start = a.split("=", 1)
        assert Path(start, "config.json").is_file(), start
        put(f"rl_{g}", rl_plan(g, f"{R}/q38-ca/rl_{g}_s20261019", start, f"q38{g}s0s1", f"q38_{g}_s0s1", f"q38-{g}", SETS,
                               f"{R}/q38-ca/sft_{g}/lf_q38{g}",
                               f"formal RL, {FMT[g]}, GRPO + S0, seed 20261019 (PREREG v2.6 section 4.9)"))
else:
    sys.exit(__doc__)
