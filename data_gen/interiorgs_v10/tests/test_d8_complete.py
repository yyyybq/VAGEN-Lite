"""q38 D8 (PREREG_Q38 3.8 D8): plan "endpoint_complete" in train_chain (gated, off unless true).

A checkpoint counts only with its COMPLETE marker (checkpoints/global_step_N/COMPLETE, vagen.q38.ckpt_callback),
not with its folder alone.  The real Chain._ppo_runs / _ppo / watch_checkpoints / evaluate with the fake sco of
test_endpoint_race (Sim: job_sco.prepare / submit / status / delete stubbed, a fake clock).  Every scenario also runs
without the key (and with false / null), whose calls must be the ones before D8.

(a) start: an endpoint folder without COMPLETE (an interrupted save, the chain's clean-up deleted the jobs): absent,
    the run is skipped as finished; on, it is submitted again (and with COMPLETE skipped as before).
(b) poll loop: the trainer ends while its endpoint folder has no COMPLETE: absent, reached (no retry, no failure);
    on, not reached: the trainer retry, or with no retry left the run is in the failure list.
(c) the legacy single run (_ppo): "no checkpoint at update" without COMPLETE only with the switch.
(d) watch_checkpoints (plan eval stop_invalid): with the switch a checkpoint is not evaluated (no job, no record)
    before its COMPLETE.
(e) evaluate: with the switch a guard-stopped run keeps only its checkpoints with COMPLETE, any other run's planned
    checkpoint without it is refused before any job.
(f) the key: true / false / null / absent only (a string such as "false", 1, ...: refused), at rl_config, before any
    PPO submit and at evaluate.
(g) together with D10 keep_full_state none and with endpoint_race_fix true.
"""

import json
from pathlib import Path
from unittest import mock

import pytest

from data_gen.interiorgs_v10 import job_sco
from data_gen.interiorgs_v10 import train_chain as T
from data_gen.interiorgs_v10.tests.test_endpoint_race import (ENDPOINT, FLOWS, Sim, finish_trainer, race,
                                                              renderer_service, second_trainer_finishes, setup_run)

OFF = {"absent": "-", "false": False, "null": None}  # "-": the key not in the plan


def plan_switch(value):
    return {} if value == "-" else {"endpoint_complete": value}


def incomplete_endpoint(d: Path) -> Path:
    """An endpoint save that did not finish: the folder (and part of the actor state), no COMPLETE."""
    ck = d / "checkpoints" / f"global_step_{ENDPOINT}"
    (ck / "actor" / "huggingface").mkdir(parents=True, exist_ok=True)
    return ck


def complete(d: Path, step: int) -> Path:
    ck = d / "checkpoints" / f"global_step_{step}"
    (ck / "actor" / "huggingface").mkdir(parents=True, exist_ok=True)
    (ck / "actor" / "huggingface" / "config.json").write_text("{}")
    (ck / "COMPLETE").write_text(str(step))
    return ck


def receipts_deleted(d: Path) -> None:
    for j in ("job_rl", "job_renderer"):
        r = d / j / "submission.json"
        r.replace(r.with_name(f"submission_{json.loads(r.read_text())['job_id']}_deleted.json"))


def go(root: Path, behave, switch, flow="default", pre=None, hook=None, rl=None, race_fix=None, **extra):
    """One _ppo_runs over run "a" (at update 100, render service and trainer running).  ``pre(d)`` before the
    chain looks, ``hook(sim, d)`` at poll 1.  Returns (sim, chain, ended, ChainError text)."""
    root.mkdir(parents=True, exist_ok=True)
    sim = Sim(root, behave)
    d = setup_run(sim, root, 100)
    if pre:
        pre(d)
    if hook:
        sim.at(1, lambda: hook(sim, d))
    plan = {"tr": str(root), "sft_dir": str(root), "endpoint": ENDPOINT, "gs_root": "/ply", "retries": 2,
            "startup_retries_separate": True, "rl_runs": {"a": {"rl": {**FLOWS[flow], **(rl or {})}}},
            **plan_switch(switch), **extra}
    if race_fix is not None:
        plan["endpoint_race_fix"] = race_fix
    chain = T.Chain(plan, sleep=sim.tick, clock=lambda: sim.t)
    err = None
    with mock.patch.multiple(job_sco, prepare=sim.prepare, submit=sim.submit, status=sim.status, delete=sim.delete), \
            mock.patch.object(T, "ORDER_GAP_S", 0):
        try:
            chain._ppo_runs("rl", ENDPOINT)
        except T.ChainError as e:
            err = str(e)
    ended = (((chain.state.get("steps") or {}).get("rl") or {}).get("jobs") or {}).get("a/ended")
    return sim, chain, ended, err


def retries_no_utc(chain):
    return {k: [{f: v for f, v in r.items() if f != "utc"} for r in rs]
            for k, rs in (chain.state.get("job_retries") or {}).items()}


def retries(chain):
    return [(r["what"], r["reason"]) for r in (chain.state.get("job_retries") or {}).get("rl/a", [])]


def submits(sim):
    return [c for c in sim.calls if c[1] in ("prepare", "submit")]


def test_patched_copy():
    assert hasattr(T.Chain, "ckpt_complete") and hasattr(T.Chain, "check_endpoint_complete_key")


# ---- (a) the start filter ------------------------------------------------------------------------------------------
def restarted_behave(sim, run, job_dir, n, calls):
    """The chain started again after its clean-up: the new trainer (n >= 2) reaches the endpoint with COMPLETE."""
    if job_dir == "job_rl":
        return second_trainer_finishes(sim, run, n, calls)
    return renderer_service(sim, run, n)


def interrupted(d):
    incomplete_endpoint(d)
    receipts_deleted(d)


@pytest.mark.parametrize("flow", sorted(FLOWS))
def test_a_start_endpoint_folder_without_complete(tmp_path, flow):
    for k, v in OFF.items():  # the old behaviour: the folder counts, the run is skipped as finished
        sim, chain, ended, err = go(tmp_path / k, restarted_behave, v, flow, pre=interrupted)
        assert sim.calls == [] and ended is None and err is None
    sim, chain, ended, err = go(tmp_path / "on", restarted_behave, True, flow, pre=interrupted)
    assert [c[2] for c in sim.calls if c[1] == "submit"] == ["job_renderer", "job_rl"]  # submitted again
    assert ended == "SUCCEEDED" and err is None
    assert (tmp_path / "on" / "rl_run_a" / "checkpoints" / f"global_step_{ENDPOINT}" / "COMPLETE").is_file()


@pytest.mark.parametrize("switch", [True, *OFF.values()])
def test_a_start_endpoint_with_complete_is_skipped(tmp_path, switch):
    sim, chain, ended, err = go(tmp_path, restarted_behave, switch,
                                pre=lambda d: (complete(d, ENDPOINT), receipts_deleted(d)))
    assert sim.calls == [] and ended is None and err is None


# ---- (b) the poll loop and the failure list --------------------------------------------------------------------------
def save_cut_behave(sim, run, job_dir, n, calls):
    """The first trainer dies at poll 1 in the middle of its endpoint save (hook: the folder, no COMPLETE); a
    resubmitted one finishes the endpoint with COMPLETE."""
    if job_dir == "job_rl":
        if n == 1:
            return "RUNNING" if sim.poll < 1 else "FAILED"
        return second_trainer_finishes(sim, run, n, calls)
    return renderer_service(sim, run, n)


def cut(sim, d):
    finish_trainer(sim, d, complete=False)
    incomplete_endpoint(d)


@pytest.mark.parametrize("flow", sorted(FLOWS))
def test_b_trainer_ends_without_complete(tmp_path, flow):
    off = {k: go(tmp_path / k, save_cut_behave, v, flow, hook=cut) for k, v in OFF.items()}
    for k, (sim, chain, ended, err) in off.items():  # reached: no retry, no failure (the old behaviour)
        assert ended == "FAILED" and err is None and retries(chain) == [] and submits(sim) == []
    assert off["absent"][0].calls == off["false"][0].calls == off["null"][0].calls
    sim, chain, ended, err = go(tmp_path / "on", save_cut_behave, True, flow, hook=cut)
    assert retries(chain) == [("trainer", "trainer ended FAILED")]  # not reached: resumed as any early end
    assert [c[2] for c in sim.calls if c[1] == "submit"] == ["job_rl"]
    assert ended == "SUCCEEDED" and err is None


@pytest.mark.parametrize("flow", sorted(FLOWS))
def test_b_no_retry_left_the_run_is_in_the_failure_list(tmp_path, flow):
    for k, v in OFF.items():
        sim, chain, ended, err = go(tmp_path / k, save_cut_behave, v, flow, hook=cut, retries=0)
        assert ended == "FAILED" and err is None
    sim, chain, ended, err = go(tmp_path / "on", save_cut_behave, True, flow, hook=cut, retries=0)
    assert ended == "FAILED" and submits(sim) == []
    assert err == f"RL runs without a checkpoint at update {ENDPOINT}: a (FAILED)"


@pytest.mark.parametrize("flow", sorted(FLOWS))
def test_b_normal_end_with_complete_is_the_same(tmp_path, flow):
    """The trainer reaches the endpoint with COMPLETE: the switch changes no call (race on and off)."""
    for gate in (True, None):
        on = race(tmp_path / f"on_{gate}", flow, gate=gate, endpoint_complete=True)
        off = race(tmp_path / f"off_{gate}", flow, gate=gate)
        assert on[0].calls == off[0].calls and on[3] == off[3]
        # utc left out: the two runs can fall in different seconds
        assert retries_no_utc(on[1]) == retries_no_utc(off[1])


# ---- (c) the legacy single run -----------------------------------------------------------------------------------
def legacy(root: Path, switch, with_complete):
    root.mkdir(parents=True, exist_ok=True)
    sim = Sim(root, lambda sim, run, job_dir, n, calls: "SUCCEEDED")
    run = root / "rl_run"
    ck = run / "checkpoints" / f"global_step_{ENDPOINT}"
    ck.mkdir(parents=True)
    if with_complete:
        (ck / "COMPLETE").write_text(str(ENDPOINT))
    chain = T.Chain({"tr": str(root), "sft_dir": str(root), "endpoint": ENDPOINT, "gs_root": "/ply",
                     **plan_switch(switch)}, sleep=sim.tick, clock=lambda: sim.t)
    with mock.patch.multiple(job_sco, prepare=sim.prepare, submit=sim.submit, status=sim.status, delete=sim.delete):
        try:
            chain._ppo("rl", ENDPOINT)
        except T.ChainError as e:
            return sim, str(e)
    return sim, None


def test_c_legacy_single_run(tmp_path):
    for k, v in OFF.items():
        assert legacy(tmp_path / k, v, False)[1] is None
    sim, err = legacy(tmp_path / "on", True, False)
    assert err == f"no checkpoint at update {ENDPOINT}"
    assert [c[1] for c in sim.calls].count("submit") == 2  # the jobs ran; only the end is judged differently
    assert legacy(tmp_path / "on_complete", True, True)[1] is None


# ---- (d) watch_checkpoints ----------------------------------------------------------------------------------------
def watch_setup(root: Path, switch):
    root.mkdir(parents=True, exist_ok=True)
    sim = Sim(root, lambda sim, run, job_dir, n, calls: "RUNNING")
    evaldir = root / "evalset"
    evaldir.mkdir()
    chain = T.Chain({"tr": str(root), "sft_dir": str(root), "endpoint": ENDPOINT, "gs_root": "/ply",
                     "rl_runs": {"a": {"rl": {}}}, "eval": {"dir": str(evaldir), "every": 50,
                                                          "stop_invalid": {"max": 0.1}}, **plan_switch(switch)},
                    sleep=sim.tick, clock=lambda: sim.t)
    d = root / "rl_run_a"
    complete(d, 50)
    ck = d / "checkpoints" / "global_step_100"  # saved (tracker, HF config) but no COMPLETE yet
    (ck / "actor" / "huggingface").mkdir(parents=True)
    (ck / "actor" / "huggingface" / "config.json").write_text("{}")
    (d / "checkpoints" / "latest_checkpointed_iteration.txt").write_text("100")
    return sim, chain, d


def watch_once(sim, chain):
    active, ended = dict(chain.rl_runs()), {}
    with mock.patch.multiple(job_sco, prepare=sim.prepare, submit=sim.submit, status=sim.status, delete=sim.delete):
        chain.watch_checkpoints(active, ended)
    return [c[4][2] for c in sim.calls if c[1] == "prepare"], active, ended


def test_d_watch_checkpoints_waits_for_complete(tmp_path):
    for k, v in OFF.items():  # the old behaviour: both saved checkpoints are evaluated
        sim, chain, d = watch_setup(tmp_path / k, v)
        prepared, active, ended = watch_once(sim, chain)
        assert prepared == ["a_050", "a_100"] and set(chain.state["checkpoint_watch"]) == {"a/50", "a/100"}
    sim, chain, d = watch_setup(tmp_path / "on", True)
    prepared, active, ended = watch_once(sim, chain)
    assert prepared == ["a_050"] and set(chain.state["checkpoint_watch"]) == {"a/50"}  # no record for 100
    assert "a" in active and ended == {}
    sim.calls.clear()
    prepared, _, _ = watch_once(sim, chain)
    assert prepared == [] and set(chain.state["checkpoint_watch"]) == {"a/50"}  # still waiting; 50 already submitted
    (d / "checkpoints" / "global_step_100" / "COMPLETE").write_text("100")
    prepared, _, _ = watch_once(sim, chain)
    assert prepared == ["a_100"] and set(chain.state["checkpoint_watch"]) == {"a/50", "a/100"}


# ---- (e) evaluate -------------------------------------------------------------------------------------------------
def evaluate_jobs(root: Path, switch, a_100_complete=False):
    """Runs a (not stopped) and b (guard-stopped); both with update 50 COMPLETE and an HF folder at 100 without
    COMPLETE (a's with it when ``a_100_complete``).  Returns (evaluation job names, ChainError text)."""
    root.mkdir(parents=True, exist_ok=True)
    evaldir = root / "evalset"
    evaldir.mkdir()
    chain = T.Chain({"tr": str(root), "sft_dir": str(root), "endpoint": 100, "gs_root": "/ply",
                     "rl_runs": {"a": {"rl": {}}, "b": {"rl": {}}}, "eval": {"dir": str(evaldir), "every": 50},
                     **plan_switch(switch)}, sleep=lambda s: None)
    chain.state["guard_stops"] = {"b": {"reason": "kl", "utc": "x"}}
    for n in ("a", "b"):
        d = root / f"rl_run_{n}"
        complete(d, 50)
        (d / "checkpoints" / "global_step_100" / "actor" / "huggingface").mkdir(parents=True)
    if a_100_complete:
        (root / "rl_run_a" / "checkpoints" / "global_step_100" / "COMPLETE").write_text("100")
    seen = []
    with mock.patch.object(T.Chain, "eval_jobs", lambda self, step, jobs: seen.append(dict(jobs))), \
            mock.patch.object(T.Chain, "tables", lambda self: None):
        try:
            chain.evaluate()
        except T.ChainError as e:
            return seen, str(e)
    return seen, None


def test_e_evaluate(tmp_path):
    for k, v in OFF.items():  # the old behaviour: b's HF folder at 100 counts as reached
        seen, err = evaluate_jobs(tmp_path / k, v)
        assert err is None and sorted(seen[0]) == ["a_050", "a_100", "b_050", "b_100"]
    seen, err = evaluate_jobs(tmp_path / "on", True)
    assert seen == [] and err.startswith("plan endpoint_complete: planned RL checkpoints without their COMPLETE")
    assert "a_100 (" in err and "rl_run_a/checkpoints/global_step_100" in err
    assert "b_050" not in err and "b_100" not in err and "a_050" not in err
    seen, err = evaluate_jobs(tmp_path / "on_a", True, a_100_complete=True)
    assert err is None and sorted(seen[0]) == ["a_050", "a_100", "b_050"]  # b stopped: only what it completed


# ---- (f) the key --------------------------------------------------------------------------------------------------
BAD = ["false", "true", 1, 0, "", [], {}]


@pytest.mark.parametrize("value", BAD)
def test_f_bad_values_refused(tmp_path, value):
    plan = {"tr": str(tmp_path), "sft_dir": str(tmp_path), "endpoint": ENDPOINT, "gs_root": "/ply",
            "rl_start_model": "/m", "rl_runs": {"a": {"rl": {}}}, "endpoint_complete": value}
    seen = []
    chain = T.Chain(dict(plan), sleep=lambda s: None)
    with mock.patch.object(T.Chain, "sh", lambda self, args, cwd=None, log=None: seen.append(args)):
        with pytest.raises(T.ChainError, match="endpoint_complete must be true or false"):
            chain.rl_config()
    assert seen == []  # before any rl-config
    sim = Sim(tmp_path, lambda *a: "RUNNING")
    with mock.patch.multiple(job_sco, prepare=sim.prepare, submit=sim.submit, status=sim.status, delete=sim.delete):
        with pytest.raises(T.ChainError, match="endpoint_complete must be true or false"):
            T.Chain(dict(plan), sleep=lambda s: None)._ppo_runs("rl", ENDPOINT)
        legacy_plan = {k: v for k, v in plan.items() if k != "rl_runs"}
        with pytest.raises(T.ChainError, match="endpoint_complete must be true or false"):
            T.Chain(dict(legacy_plan, tr=str(tmp_path / "l")), sleep=lambda s: None)._ppo("rl", ENDPOINT)
    assert sim.calls == []  # nothing submitted
    (tmp_path / "evalset").mkdir()
    with pytest.raises(T.ChainError, match="endpoint_complete must be true or false"):
        T.Chain(dict(plan, eval={"dir": str(tmp_path / "evalset")}), sleep=lambda s: None).evaluate()


@pytest.mark.parametrize("value", [True, False, None])
def test_f_good_values(tmp_path, value):
    chain = T.Chain({"tr": str(tmp_path), "sft_dir": str(tmp_path), "endpoint": ENDPOINT, "gs_root": "/ply",
                     "endpoint_complete": value}, sleep=lambda s: None)
    chain.check_endpoint_complete_key()
    d = tmp_path / "r"
    (d / "checkpoints" / "global_step_5").mkdir(parents=True)
    assert chain.ckpt_complete(d, 5) is (not value)  # the folder alone counts only without the switch
    (d / "checkpoints" / "global_step_5" / "COMPLETE").write_text("5")
    assert chain.ckpt_complete(d, 5) and not chain.ckpt_complete(d, 6)


# ---- (g) with D10 keep_full_state none and with endpoint_race_fix true ---------------------------------------------
@pytest.mark.parametrize("flow", sorted(FLOWS))
def test_g_with_d10_none(tmp_path, flow):
    rl = {"keep_full_state": "none"}
    # start: interrupted endpoint save, no trainer job: absent, skipped; on, not submitted (D10: the run has a
    # checkpoint folder), recorded, the step fails
    sim, chain, ended, err = go(tmp_path / "start_off", restarted_behave, "-", flow, pre=interrupted, rl=rl)
    assert sim.calls == [] and err is None and "no_resume" not in chain.state
    sim, chain, ended, err = go(tmp_path / "start_on", restarted_behave, True, flow, pre=interrupted, rl=rl)
    assert sim.calls == [] and chain.state["no_resume"]["a"]["at"] == "start"
    assert err.startswith(f"RL runs without a checkpoint at update {ENDPOINT}: a (not submitted: D10 keep_full_state")
    # poll loop: the trainer dies in the endpoint save: absent, reached; on, no resubmission (D10), in the failure list
    sim, chain, ended, err = go(tmp_path / "poll_off", save_cut_behave, "-", flow, hook=cut, rl=rl)
    assert ended == "FAILED" and err is None and "no_resume" not in chain.state and submits(sim) == []
    sim, chain, ended, err = go(tmp_path / "poll_on", save_cut_behave, True, flow, hook=cut, rl=rl)
    assert submits(sim) == [] and retries(chain) == []
    assert ended.startswith("FAILED; D10 keep_full_state none") and f"global_step_{ENDPOINT}" in ended
    assert err.startswith(f"RL runs without a checkpoint at update {ENDPOINT}: a (FAILED; D10")


@pytest.mark.parametrize("flow", sorted(FLOWS))
def test_g_with_endpoint_race_fix(tmp_path, flow):
    """endpoint_race_fix true reads COMPLETE already (endpoint_done); D8 adds the start filter, reached and the
    failure list: the same calls as D8 alone for an endpoint folder without COMPLETE."""
    for k, kw in {"retry": {}, "no_retry": {"retries": 0}}.items():
        both = go(tmp_path / f"both_{k}", save_cut_behave, True, flow, hook=cut, race_fix=True, **kw)
        alone = go(tmp_path / f"alone_{k}", save_cut_behave, True, flow, hook=cut, **kw)
        race_only = go(tmp_path / f"race_{k}", save_cut_behave, "-", flow, hook=cut, race_fix=True, **kw)
        assert both[0].calls == alone[0].calls and both[2:] == alone[2:]
        assert race_only[2] == "FAILED" and race_only[3] is None  # without D8: the folder counts (the old hole)
    assert both[3] == f"RL runs without a checkpoint at update {ENDPOINT}: a (FAILED)"
    sim, chain, ended, err = go(tmp_path / "start_both", restarted_behave, True, flow, pre=interrupted, race_fix=True)
    assert [c[2] for c in sim.calls if c[1] == "submit"] == ["job_renderer", "job_rl"] and ended == "SUCCEEDED"
