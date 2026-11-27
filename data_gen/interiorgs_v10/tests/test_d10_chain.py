"""q38 D10 (q38/tmp_tests/k_item7/d10/D10_DIFF.md): plan rl "keep_full_state" in train_chain (gated, off unless set).

The real Chain._ppo_runs poll loop with the fake sco of test_endpoint_race (Sim: job_sco.prepare / submit / status /
delete stubbed, a fake clock); every scenario also runs without the key (and with "latest"), whose calls must be the
ones before D10.

(a) none, trainer FAILED after a checkpoint: no resubmission, the run ends with the D10 reason (state["no_resume"]),
    the step fails; absent / latest: the trainer retry as before.
(b) none, trainer FAILED before any checkpoint: the same calls as absent (the retry).
(c) none, render service FAILED after a checkpoint: no resubmission (the trainer job is deleted as when the retries
    are used up); absent: the renderer retry as before.
(d) none, render service FAILED before any checkpoint: the same calls as absent.
(e) none, a run with checkpoints and no trainer job (the chain's clean-up deleted it): not submitted, recorded, the
    step fails; absent: a new trainer and render service as before.
(f) none, the normal end at the endpoint: no D10 record, the step passes.
(g) rl-config: --keep-full-state is passed only when set; the refusals (value, QA env, extension, no rl_runs) come
    before any rl-config runs.
"""

import json
import time
from pathlib import Path
from unittest import mock

import pytest

from data_gen.interiorgs_v10 import job_sco
from data_gen.interiorgs_v10 import train_chain as T
from data_gen.interiorgs_v10.tests.test_endpoint_race import (ENDPOINT, FLOWS, Sim, finish_trainer, make_chain, race,
                                                              renderer_dies_behave, renderer_service, setup_run,
                                                              trainer_fails_behave)

KEEPS = {"absent": None, "latest": "latest", "none": "none"}


def checkpoint(d: Path, step: int) -> Path:
    """A checkpoint the running trainer saved (HF only, as with none; its COMPLETE marker and the tracker)."""
    ck = d / "checkpoints" / f"global_step_{step}"
    (ck / "actor" / "huggingface").mkdir(parents=True, exist_ok=True)
    (ck / "COMPLETE").write_text(str(step))
    (d / "checkpoints" / "latest_checkpointed_iteration.txt").write_text(str(step))
    return ck


def receipts_deleted(d: Path) -> None:
    """What job_sco.delete leaves when the chain's clean-up ran: submission_<id>_deleted.json."""
    for j in ("job_rl", "job_renderer"):
        r = d / j / "submission.json"
        r.replace(r.with_name(f"submission_{json.loads(r.read_text())['job_id']}_deleted.json"))


def go(root: Path, behave, keep, flow="default", ckpt_at=None, pre=None):
    """One _ppo_runs over run "a" (at update 100, render service and trainer running); ``ckpt_at``: the checkpoint
    of update 50 saved before the chain looks (None: no checkpoint).  Returns (sim, chain, ended, ChainError text)."""
    root.mkdir(parents=True, exist_ok=True)
    sim = Sim(root, behave)
    d = setup_run(sim, root, 100)
    if ckpt_at is not None:
        checkpoint(d, ckpt_at)
    if pre:
        pre(d)
    rl = dict(FLOWS[flow])
    if keep is not None:
        rl["keep_full_state"] = keep
    chain = make_chain(root, sim, True, rl)
    err = None
    with mock.patch.multiple(job_sco, prepare=sim.prepare, submit=sim.submit, status=sim.status, delete=sim.delete), \
            mock.patch.object(T, "ORDER_GAP_S", 0):
        try:
            chain._ppo_runs("rl", ENDPOINT)
        except T.ChainError as e:
            err = str(e)
    ended = (((chain.state.get("steps") or {}).get("rl") or {}).get("jobs") or {}).get("a/ended")
    return sim, chain, ended, err


def resubmissions(sim):
    return [c for c in sim.calls if c[1] in ("prepare", "submit")]


def retries(chain):
    return [(r["what"], r["reason"]) for r in (chain.state.get("job_retries") or {}).get("rl/a", [])]


def test_patched_copy():
    assert hasattr(T.Chain, "no_resume_reason") and hasattr(T.Chain, "check_keep_full_state")


@pytest.mark.parametrize("flow", sorted(FLOWS))
def test_a_trainer_failed_after_a_checkpoint(tmp_path, flow):
    r = {k: go(tmp_path / k, trainer_fails_behave, v, flow, ckpt_at=50) for k, v in KEEPS.items()}
    sim, chain, ended, err = r["none"]
    assert resubmissions(sim) == [] and retries(chain) == []
    assert ended.startswith("FAILED; D10 keep_full_state none: no resubmission") and "global_step_50" in ended
    assert chain.state["no_resume"]["a"]["ended"] == ended and "global_step_50" in chain.state["no_resume"]["a"]["reason"]
    assert err.startswith(f"RL runs without a checkpoint at update {ENDPOINT}: a (FAILED; D10 keep_full_state none")
    assert sorted(c[2] for c in sim.calls if c[1] == "delete") == ["job_renderer", "job_rl"]  # the step's clean-up
    assert (tmp_path / "none" / "rl_run_a" / "checkpoints" / "global_step_50" / "COMPLETE").exists()  # left as it is
    for k in ("absent", "latest"):  # the trainer retry as before (resume from the last checkpoint)
        sim_k, chain_k, ended_k, err_k = r[k]
        assert retries(chain_k) == [("trainer", "trainer ended FAILED")] and err_k is None and ended_k == "SUCCEEDED"
        assert "no_resume" not in chain_k.state
    assert r["absent"][0].calls == r["latest"][0].calls


@pytest.mark.parametrize("flow", sorted(FLOWS))
def test_b_trainer_failed_before_any_checkpoint(tmp_path, flow):
    r = {k: go(tmp_path / k, trainer_fails_behave, v, flow) for k, v in KEEPS.items()}
    assert r["none"][0].calls == r["absent"][0].calls == r["latest"][0].calls
    for k in KEEPS:
        assert retries(r[k][1]) == [("trainer", "trainer ended FAILED")] and r[k][2] == "SUCCEEDED" and r[k][3] is None
        assert "no_resume" not in r[k][1].state


@pytest.mark.parametrize("flow", sorted(FLOWS))
def test_c_renderer_failed_after_a_checkpoint(tmp_path, flow):
    r = {k: go(tmp_path / k, renderer_dies_behave, v, flow, ckpt_at=50) for k, v in KEEPS.items()}
    sim, chain, ended, err = r["none"]
    assert resubmissions(sim) == [] and retries(chain) == []
    assert ended.startswith("renderer FAILED; D10 keep_full_state none") and chain.state["no_resume"]["a"]["ended"] == ended
    assert "a (renderer FAILED; D10" in err
    # the trainer cannot go on without its render service: its job is deleted at once (as with the retries used up),
    # then the step's clean-up deletes the dead service's receipt
    assert [(c[1], c[2]) for c in sim.calls] == [("delete", "job_rl"), ("delete", "job_renderer")]
    assert sim.live_deletes == [(1, "job_rl", "pt-job_rl-1", "RUNNING")]
    for k in ("absent", "latest"):
        assert retries(r[k][1]) == [("renderer", "render service ended FAILED")] and r[k][2] == "SUCCEEDED"
        assert r[k][3] is None
    assert r["absent"][0].calls == r["latest"][0].calls


@pytest.mark.parametrize("flow", sorted(FLOWS))
def test_d_renderer_failed_before_any_checkpoint(tmp_path, flow):
    r = {k: go(tmp_path / k, renderer_dies_behave, v, flow) for k, v in KEEPS.items()}
    assert r["none"][0].calls == r["absent"][0].calls == r["latest"][0].calls
    for k in KEEPS:
        assert retries(r[k][1]) == [("renderer", "render service ended FAILED")] and r[k][2] == "SUCCEEDED"
        assert "no_resume" not in r[k][1].state


@pytest.mark.parametrize("flow", sorted(FLOWS))
def test_e_run_with_checkpoints_and_no_trainer_job_is_not_submitted(tmp_path, flow):
    r = {k: go(tmp_path / k, trainer_fails_behave, v, flow, ckpt_at=50, pre=receipts_deleted) for k, v in KEEPS.items()}
    sim, chain, ended, err = r["none"]
    assert sim.calls == [] and sim.live_deletes == []  # nothing submitted, nothing deleted
    rec = chain.state["no_resume"]["a"]
    assert rec["at"] == "start" and "global_step_50" in rec["reason"]
    assert err == (f"RL runs without a checkpoint at update {ENDPOINT}: a (not submitted: {rec['reason']})")
    assert json.loads((tmp_path / "none" / "progress.json").read_text())["no_resume"]["a"] == rec  # saved
    for k in ("absent", "latest"):  # a new trainer (and render service), as before
        sim_k = r[k][0]
        assert [c[2] for c in sim_k.calls if c[1] == "submit"] and r[k][2] == "SUCCEEDED" and r[k][3] is None
        assert "no_resume" not in r[k][1].state
    assert r["absent"][0].calls == r["latest"][0].calls


@pytest.mark.parametrize("flow", sorted(FLOWS))
def test_e_a_running_trainer_with_checkpoints_is_watched(tmp_path, flow):
    """Its trainer job still there (the one that saved the checkpoints): the run is watched as before."""
    r = {k: go(tmp_path / k, trainer_goes_on_behave, v, flow, ckpt_at=50) for k, v in KEEPS.items()}
    assert r["none"][0].calls == r["absent"][0].calls == r["latest"][0].calls
    for k in KEEPS:
        assert r[k][2] == "SUCCEEDED" and r[k][3] is None and resubmissions(r[k][0]) == []
        assert "no_resume" not in r[k][1].state


def trainer_goes_on_behave(sim, run, job_dir, n, calls):
    """The trainer that saved update 50 trains on and reaches the endpoint at poll 2."""
    if job_dir == "job_rl":
        if sim.poll < 2:
            return "RUNNING"
        if not (run / "checkpoints" / f"global_step_{ENDPOINT}" / "COMPLETE").exists():
            finish_trainer(sim, run)
        return "SUCCEEDED"
    return renderer_service(sim, run, n)


@pytest.mark.parametrize("flow", sorted(FLOWS))
def test_f_normal_end_at_the_endpoint(tmp_path, flow):
    for k, v in KEEPS.items():
        extra = {"keep_full_state": v} if v else {}
        sim, chain, d, ended = race(tmp_path / k, flow, gate=True, rl_extra=extra)
        assert ended == "SUCCEEDED" and resubmissions(sim) == [] and sim.live_deletes == []
        assert "no_resume" not in chain.state and not retries(chain)
    # without the endpoint race switch: none does not resubmit at the endpoint either (the run has its checkpoint)
    sim, chain, d, ended = race(tmp_path / "none_off", flow, gate=None, rl_extra={"keep_full_state": "none"})
    assert resubmissions(sim) == [] and not retries(chain) and ended == "renderer SUCCEEDED"
    sim, chain, d, ended = race(tmp_path / "absent_off", flow, gate=None)
    assert retries(chain) == [("renderer", "render service ended SUCCEEDED")]  # the old race (test_endpoint_race ii)


# ---- (g) rl-config ------------------------------------------------------------------------------------------------


def rl_config_calls(root: Path, rl_runs=None, rl=None, **extra):
    plan = {"tr": str(root), "sft_dir": str(root), "endpoint": ENDPOINT, "gs_root": "/ply", "rl_start_model": "/m",
            "rl": dict(rl or {}), **extra}
    if rl_runs is not None:
        plan["rl_runs"] = rl_runs
    chain = T.Chain(plan, sleep=lambda s: None, clock=time.time)
    seen = []
    with mock.patch.object(T.Chain, "sh", lambda self, args, cwd=None, log=None: seen.append(list(args))):
        chain.rl_config()
    return seen


def flag(args, name="--keep-full-state"):
    return [args[i + 1] for i, a in enumerate(args) if a == name]


def test_g_rl_config_flag(tmp_path):
    runs = {"s0": {"rl": {"seed": 1}}, "v4": {"rl": {"seed": 1, "keep_full_state": "latest"}}}
    seen = rl_config_calls(tmp_path / "1", runs)
    assert [flag(a) for a in seen] == [[], ["latest"]]
    seen = rl_config_calls(tmp_path / "2", runs, rl={"keep_full_state": "none"})
    assert [flag(a) for a in seen] == [["none"], ["latest"]]
    before = rl_config_calls(tmp_path / "3", {"s0": {"rl": {"seed": 1}}})
    assert flag(before[0]) == [] and "--keep-full-state" not in before[0]
    (with_none,) = rl_config_calls(tmp_path / "3", {"s0": {"rl": {"seed": 1, "keep_full_state": "none"}}})
    i = with_none.index("--keep-full-state")
    assert with_none[i + 1] == "none" and with_none[:i] + with_none[i + 2:] == before[0]  # only the flag added
    # latest goes with an extension (it resumes); the legacy single run takes the flag too
    assert flag(rl_config_calls(tmp_path / "4", {"s0": {"rl": {"keep_full_state": "latest", "extend": {"to": 600}}}})[0]) \
        == ["latest"]
    assert flag(rl_config_calls(tmp_path / "5", rl={"keep_full_state": "latest"})[0]) == ["latest"]


@pytest.mark.parametrize("case, match", [
    ({"rl_runs": {"s0": {"rl": {"keep_full_state": "all"}}}}, "latest, none or absent"),
    ({"rl_runs": {"s0": {"rl": {"keep_full_state": True}}}}, "latest, none or absent"),
    ({"rl_runs": {"s0": {"rl": {"keep_full_state": "none", "env": "p0_qa", "rows": "r", "val_rows": "v"}}}},
     "not of the QA env"),
    ({"rl_runs": {"s0": {"rl": {"keep_full_state": "none", "extend": {"to": 600}}}}}, "no extension"),
    ({"rl_runs": {"s0": {"rl": {"keep_full_state": "none"}}}, "extend_to": 600}, "no extension"),
    ({"rl": {"keep_full_state": "none"}}, "is for plan rl_runs"),
    ({"rl_runs": {"a_ok": {"rl": {}}, "b": {"rl": {"keep_full_state": "nope"}}}}, "latest, none or absent"),
])
def test_g_rl_config_refusals(tmp_path, case, match):
    case = dict(case)
    seen = []
    plan = {"tr": str(tmp_path), "sft_dir": str(tmp_path), "endpoint": ENDPOINT, "gs_root": "/ply",
            "rl_start_model": "/m", **case}
    chain = T.Chain(plan, sleep=lambda s: None, clock=time.time)
    with mock.patch.object(T.Chain, "sh", lambda self, args, cwd=None, log=None: seen.append(list(args))):
        with pytest.raises(T.ChainError, match=match):
            chain.rl_config()
    assert seen == []  # refused before any rl-config ran (the other runs' too)


def test_no_resume_reason(tmp_path):
    plan = {"tr": str(tmp_path), "sft_dir": str(tmp_path), "endpoint": ENDPOINT, "gs_root": "/ply",
            "rl_runs": {"n": {"rl": {"keep_full_state": "none"}}, "l": {"rl": {"keep_full_state": "latest"}},
                        "o": {"rl": {}}}}
    chain = T.Chain(plan, sleep=lambda s: None, clock=time.time)
    runs = chain.rl_runs()
    assert all(chain.no_resume_reason(r) is None for r in runs.values())  # no checkpoint folder
    for n, r in runs.items():
        (r["run_dir"] / "checkpoints" / "global_step_x").mkdir(parents=True)  # not a step: ignored
    assert all(chain.no_resume_reason(r) is None for r in runs.values())
    for n, r in runs.items():
        for s in (50, 100):
            (r["run_dir"] / "checkpoints" / f"global_step_{s}").mkdir()
    assert "global_step_100" in chain.no_resume_reason(runs["n"])
    assert chain.no_resume_reason(runs["l"]) is None and chain.no_resume_reason(runs["o"]) is None
