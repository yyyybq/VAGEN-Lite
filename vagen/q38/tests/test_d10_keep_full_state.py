"""D10 (q38/tmp_tests/k_item7/d10/D10_DIFF.md): trainer.ckpt_keep_full_state, gated, off unless set.

- none: every checkpoint, the newest and the endpoint's too, keeps only actor/huggingface and its marker files; the
  callback and the contract refuse it without save_contents [hf_model] and resume_mode disable;
- latest: the trainer's _save_checkpoint cuts the earlier COMPLETE checkpoints before the parent's save, so at most one
  full training state is on disk during a save (two without D10), and the tree after each save is the one without D10;
- off (key absent or null): the callback, the mixin, the contract and training_prep as before (training_prep's config
  and report byte for byte against the code before D10, D10_ORIG);
- the start-up check (ppo_v1 main, checkpoint_state_problem) and the rl-config switch (training_prep --keep-full-state).

Run (login node, 1 thread):
    OMP_NUM_THREADS=1 ... nice -n 19 python -B -m pytest vagen/q38/tests/test_d10_keep_full_state.py -q -p no:cacheprovider
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from omegaconf import OmegaConf

from data_gen.interiorgs_v10 import training_prep as tp
from vagen.q38 import contract as C
from vagen.q38.tests.sampler_fixtures import work_dir
from vagen.q38.tests.test_contract import Base, put
from vagen.q38.tests.test_trainer import ckpt_config, write_checkpoint

SC = "actor_rollout_ref.actor.checkpoint.save_contents"
NONE = {"ckpt_keep_full_state": "none", "resume_mode": "disable"}
LATEST = {"ckpt_keep_full_state": "latest", "resume_mode": "auto"}
STEPS = range(50, 350, 50)  # the matrix: a checkpoint every 50 updates to 300, every one a milestone
SRC = Path(tp.__file__).resolve().parents[2]
Y8 = Path("/mnt/umm/users/yinbaiqiao/VAGEN-Lite/exps/vagen_active_spatial/interiorgs_v10_train_q3s3_20261027"
          "/rl_qw3v4s3/ppo.yaml")
needs_y8 = pytest.mark.skipif(not (Y8.is_file() and tp.Q38_VERL_DEFAULT.is_file()),
                              reason=f"needs the 8B V4 config {Y8} and the q38 verl tree")


def none_config(root):
    cfg = ckpt_config(root, **NONE)
    cfg.actor_rollout_ref.actor.checkpoint.save_contents = ["hf_model"]
    return cfg


def hf_only_save(root: Path, step: int) -> Path:
    """What V1's _save_checkpoint leaves with save_contents [hf_model] (TB:1005-1090): the HF export and the files the
    FSDP manager writes beside it, data.pt, the TQ snapshot, the tracker (no model / optimizer shards)."""
    folder = root / f"global_step_{step}"
    (folder / "actor" / "huggingface").mkdir(parents=True)
    (folder / "actor" / "huggingface" / "model.safetensors").write_text("hf")
    (folder / "actor" / "fsdp_config.json").write_text("{}")
    (folder / "data.pt").write_text("d")
    (folder / "transfer_queue").mkdir()
    (folder / "transfer_queue" / "snapshot.bin").write_text("tq")
    (root / "latest_checkpointed_iteration.txt").write_text(str(step))
    return folder


def steps_of(root: Path):
    return sorted(int(p.name.split("_")[-1]) for p in root.glob("global_step_*"))


def tree(root: Path):
    return sorted(str(p.relative_to(root)) for p in root.rglob("*"))


# ---- none -------------------------------------------------------------------------------------------------------


def test_none_every_checkpoint_keeps_only_its_hf_export():
    from vagen.q38.ckpt_callback import COMPLETE, METADATA, VagenCheckpointCallback, has_full_state, retained_steps

    with work_dir("d10_none") as tmp:
        root = Path(tmp) / "checkpoints"
        root.mkdir()
        cb = VagenCheckpointCallback(config=none_config(root))
        assert cb.keep_full_state == "none"
        saved = []
        for step in STEPS:
            folder = hf_only_save(root, step)
            cb.on_save(trainer=None, global_step=step, checkpoint_dir=str(folder))
            saved.append(step)
            # the newest (the endpoint's at 300) too: the HF export, COMPLETE and its metadata
            assert sorted(p.name for p in folder.iterdir()) == [COMPLETE, "actor", METADATA]
            assert [p.name for p in (folder / "actor").iterdir()] == ["huggingface"]
            meta = json.loads((folder / METADATA).read_text())
            assert meta["global_step"] == step and meta["has_hf_model"]
            assert not meta["has_dataloader_state"] and not meta["has_transfer_queue"]
            assert set(steps_of(root)) == retained_steps(saved, 50, 2) | {step}
            for s in steps_of(root):
                f = root / f"global_step_{s}"
                assert (f / COMPLETE).read_text() == str(s)
                assert (f / "actor" / "huggingface" / "model.safetensors").exists() and not has_full_state(f)
                assert not (f / "data.pt").exists() and not (f / "transfer_queue").exists()
        assert steps_of(root) == list(STEPS)
        # a 25-update cadence keeps the same retention (milestones + the latest 2 others), all HF only
    with work_dir("d10_none25") as tmp:
        root = Path(tmp) / "checkpoints"
        root.mkdir()
        cb = VagenCheckpointCallback(config=none_config(root))
        for step in range(25, 325, 25):
            cb.on_save(trainer=None, global_step=step, checkpoint_dir=str(hf_only_save(root, step)))
        assert steps_of(root) == [50, 100, 150, 200, 225, 250, 275, 300]
        assert not any(has_full_state(root / f"global_step_{s}") for s in steps_of(root))


def test_none_with_full_shards_cuts_them_too_and_needs_the_export():
    """Shards in a none folder (written by hand, or by a config the callback was not built from) are cut as well;
    a save without the HF export gets no COMPLETE (as before)."""
    from vagen.q38.ckpt_callback import COMPLETE, VagenCheckpointCallback, has_full_state

    with work_dir("d10_none_full") as tmp:
        root = Path(tmp)
        cb = VagenCheckpointCallback(config=none_config(root))
        folder = write_checkpoint(root, 50)
        assert has_full_state(folder)
        cb.on_save(trainer=None, global_step=50, checkpoint_dir=str(folder))
        assert not has_full_state(folder) and (folder / COMPLETE).exists()
        folder = write_checkpoint(root, 100, hf=False)
        with pytest.raises(RuntimeError, match="refusing COMPLETE"):
            cb.on_save(trainer=None, global_step=100, checkpoint_dir=str(folder))
        assert not (folder / COMPLETE).exists() and has_full_state(folder)  # left alone, as prune_to_hf leaves it


def test_callback_refusals_and_off():
    from vagen.q38.ckpt_callback import VagenCheckpointCallback, keep_full_state

    with work_dir("d10_refuse") as tmp:
        root = Path(tmp)
        with pytest.raises(ValueError, match="none saves the HF export only"):
            VagenCheckpointCallback(config=ckpt_config(root, **NONE))  # the full save contents
        cfg = none_config(root)
        cfg.trainer.resume_mode = "auto"
        with pytest.raises(ValueError, match="never resumes"):
            VagenCheckpointCallback(config=cfg)
        cfg = ckpt_config(root, ckpt_keep_full_state="latest")
        cfg.actor_rollout_ref.actor.checkpoint.save_contents = ["hf_model"]
        with pytest.raises(ValueError, match="latest resumes from the newest"):
            VagenCheckpointCallback(config=cfg)
        for bad in ("all", "None", True, 1):
            with pytest.raises(ValueError, match="must be one of"):
                VagenCheckpointCallback(config=ckpt_config(root, ckpt_keep_full_state=bad))
        assert VagenCheckpointCallback(config=ckpt_config(root, ckpt_keep_full_state=None)).keep_full_state is None
        assert VagenCheckpointCallback(config=ckpt_config(root)).keep_full_state is None
        assert VagenCheckpointCallback(config=ckpt_config(root, ckpt_keep_full_state="latest")).keep_full_state == "latest"
        assert keep_full_state(OmegaConf.create({})) is None


# ---- latest: the trainer's _save_checkpoint ---------------------------------------------------------------------------


class _Parent:
    """V1's _save_checkpoint as far as the disk goes (TB:1005-1090): the full save, then the callback's on_save."""

    def _save_checkpoint(self):
        from vagen.q38.ckpt_callback import has_full_state

        folder = write_checkpoint(self.root, self.global_steps)
        self.during.append([s for s in steps_of(self.root) if has_full_state(self.root / f"global_step_{s}")])
        self.callback.on_save(trainer=None, global_step=self.global_steps, checkpoint_dir=str(folder))
        return "saved"


def run_saves(root: Path, extra: dict, steps):
    from vagen.q38.ckpt_callback import VagenCheckpointCallback
    from vagen.q38.trainer import VagenTrainerMixin

    class Trainer(VagenTrainerMixin, _Parent):
        pass

    t = object.__new__(Trainer)  # only what _save_checkpoint reads: config, global_steps
    t.config = ckpt_config(root, **extra)
    t.root, t.during, t.trees = root, [], []
    t.callback = VagenCheckpointCallback(config=t.config)
    for s in steps:
        t.global_steps = s
        assert t._save_checkpoint() == "saved"
        t.trees.append(tree(root))
    return t


def test_latest_one_full_state_during_a_save_same_tree_after():
    runs = {}
    for name, extra in (("absent", {}), ("null", {"ckpt_keep_full_state": None}), ("latest", LATEST)):
        with work_dir(f"d10_latest_{name}") as tmp:
            root = Path(tmp) / "checkpoints"
            root.mkdir()
            runs[name] = run_saves(root, extra, STEPS)
    two = [[50]] + [[s - 50, s] for s in STEPS if s > 50]
    assert runs["absent"].during == runs["null"].during == two  # without D10: the previous resume point + the save
    assert runs["latest"].during == [[s] for s in STEPS]  # latest: the save is the only full state
    assert runs["latest"].trees == runs["absent"].trees == runs["null"].trees  # after every save: the same tree


def test_latest_resumed_run_and_other_modes_untouched():
    from vagen.q38.ckpt_callback import has_full_state, prune_before_save

    with work_dir("d10_latest_resume") as tmp:
        root = Path(tmp) / "checkpoints"
        root.mkdir()
        t = run_saves(root, LATEST, (50, 100))
        t.during.clear()
        for s in (150, 200):  # resumed from 100 (a new trainer object, the same folder)
            t.global_steps = s
            t._save_checkpoint()
        assert t.during == [[150], [200]]
        assert [s for s in steps_of(root) if has_full_state(root / f"global_step_{s}")] == [200]
        before = tree(root)
        for extra in ({}, {"ckpt_keep_full_state": None}, NONE):
            assert prune_before_save(ckpt_config(root, **extra), 999) == {}
        assert tree(root) == before
        # a step folder at or above the save's step (a save that never finished) is never cut
        (root / "global_step_250").mkdir()
        assert prune_before_save(ckpt_config(root, **LATEST), 250) == {200: [
            "actor/model_world_size_8_rank_0.pt", "actor/optim_world_size_8_rank_0.pt", "checkpoint_metadata.json",
            "data.pt", "transfer_queue"]}
        assert not has_full_state(root / "global_step_200")


def test_save_checkpoint_override_is_the_only_one():
    from verl.trainer.ppo.v1.trainer_base import PPOTrainer

    from vagen.q38.trainer import VagenColocateAsyncTrainer, VagenSyncTrainer, VagenTrainerMixin

    for cls in (VagenSyncTrainer, VagenColocateAsyncTrainer):
        assert [c for c in cls.__mro__ if "_save_checkpoint" in vars(c)] == [VagenTrainerMixin, PPOTrainer]


# ---- the start-up check -----------------------------------------------------------------------------------------------


def test_start_up_check():
    from vagen.q38.ckpt_callback import checkpoint_state_problem, prune_to_hf

    with work_dir("d10_start") as tmp:
        root = Path(tmp) / "checkpoints"
        for extra in ({}, NONE, LATEST):  # no checkpoint folder yet: every mode starts
            assert checkpoint_state_problem(ckpt_config(root, **extra)) is None
        root.mkdir()
        assert checkpoint_state_problem(none_config(root)) is None  # an empty folder
        write_checkpoint(root, 50)
        assert checkpoint_state_problem(ckpt_config(root)) is None  # off: never
        assert checkpoint_state_problem(ckpt_config(root, resume_mode="auto")) is None
        msg = checkpoint_state_problem(none_config(root))
        assert msg.startswith("D10 keep_full_state none") and "['global_step_50']" in msg and "step 0" in msg
        (root / "global_step_7").mkdir()  # a folder without COMPLETE counts too
        assert "['global_step_7', 'global_step_50']" in checkpoint_state_problem(none_config(root))
        (root / "global_step_7").rmdir()
        latest = ckpt_config(root, **LATEST)
        assert checkpoint_state_problem(latest) is None  # the tracker names a full state: resumes from it
        prune_to_hf(root / "global_step_50")  # cut before a save that did not finish
        assert "has no training state any more" in checkpoint_state_problem(latest)
        assert checkpoint_state_problem(ckpt_config(root, ckpt_keep_full_state="latest", resume_mode="disable")) is None
        assert checkpoint_state_problem(ckpt_config(root, resume_mode="auto")) is None  # off: V1 as before
        (root / "latest_checkpointed_iteration.txt").write_text("x")
        assert "not a step" in checkpoint_state_problem(latest)
        # the tracker names a folder that is not there: V1's find_latest_ckpt_path gives None (as without D10)
        (root / "latest_checkpointed_iteration.txt").write_text("100")
        assert checkpoint_state_problem(latest) is None


class _Reached(Exception):
    pass


def test_ppo_v1_main_stops_before_verl(monkeypatch, capsys):
    """ppo_v1 main exits 2 on a checkpoint folder that does not fit the mode, before verl's start-up checks and Ray;
    without the key it goes on as before (here up to verl's auto_set_device, stubbed)."""
    import verl.utils.device

    from vagen.q38 import ppo_v1

    def reached(cfg):
        raise _Reached()

    monkeypatch.setattr(ppo_v1, "prepare_config", lambda cfg, endpoint: cfg)
    monkeypatch.setattr(ppo_v1.contract, "check", lambda cfg, endpoint: {"derived": {"run_dir": None}})
    monkeypatch.setattr(ppo_v1.contract, "summary", lambda report: "contract stub")
    monkeypatch.setattr(verl.utils.device, "auto_set_device", reached)
    with work_dir("d10_ppo_v1") as tmp:
        root = Path(tmp) / "checkpoints"
        root.mkdir()
        write_checkpoint(root, 50)
        for name, cfg, stops in (("none", none_config(root), True), ("off", ckpt_config(root, resume_mode="auto"), False),
                                 ("latest", ckpt_config(root, **LATEST), False)):
            path = Path(tmp) / f"{name}.yaml"
            OmegaConf.save(cfg, path)
            if stops:
                with pytest.raises(SystemExit) as e:
                    ppo_v1.main(["--config", str(path), "--endpoint", "300"])
                assert e.value.code == 2
                assert "[q38] D10 keep_full_state none" in capsys.readouterr().out
            else:
                with pytest.raises(_Reached):
                    ppo_v1.main(["--config", str(path), "--endpoint", "300"])


# ---- the contract -----------------------------------------------------------------------------------------------------


class D10ContractTest(Base):
    def entries(self, report, key):
        return [e for e in report["expected"] if e["key"] == key]

    def test_off_is_as_before(self):
        report = self.evaluate(self.base())
        self.assertTrue(report["passed"], C.summary(report))
        self.assertEqual([e["applies"] for e in self.entries(report, SC)], [True, False])
        self.assertEqual([e["applies"] for e in self.entries(report, "trainer.resume_mode")], [False])
        (k,) = self.entries(report, "trainer.ckpt_keep_full_state")
        self.assertTrue(k["applies"] and k["ok"])
        self.assertEqual(C.CONTRACT_VERSION, 1)
        cfg = self.base()
        put(cfg, "trainer.ckpt_keep_full_state", None)
        self.assertTrue(self.evaluate(cfg)["passed"])
        put(cfg, SC, ["hf_model"])  # off still needs the full state (the save_contents rule as before)
        self.assertViolates(cfg, SC)

    def test_none(self):
        cfg = self.base()
        put(cfg, "trainer.ckpt_keep_full_state", "none")
        report = self.assertViolates(cfg, SC)  # the full contents and resume_mode auto: both refused
        self.assertIn("trainer.resume_mode", report["violations"])
        put(cfg, SC, ["hf_model"])
        report = self.assertViolates(cfg, "trainer.resume_mode")
        self.assertNotIn(SC, report["violations"])
        put(cfg, "trainer.resume_mode", "disable")
        report = self.evaluate(cfg)
        self.assertTrue(report["passed"], C.summary(report))
        self.assertEqual([e["applies"] for e in self.entries(report, SC)], [False, True])

    def test_latest(self):
        cfg = self.base()
        put(cfg, "trainer.ckpt_keep_full_state", "latest")
        self.assertTrue(self.evaluate(cfg)["passed"])
        put(cfg, SC, ["hf_model"])
        self.assertViolates(cfg, SC)

    def test_bad_values(self):
        for value in ("all", "None", True):
            with self.subTest(value=value):
                cfg = self.base()
                put(cfg, "trainer.ckpt_keep_full_state", value)
                self.assertViolates(cfg, "trainer.ckpt_keep_full_state")


# ---- training_prep rl-config --keep-full-state ------------------------------------------------------------------------


@needs_y8
def test_prep_switch_changes_only_its_keys():
    y8 = yaml.safe_load(Y8.read_text())
    off, rep_off = tp.q38_ppo_config(copy.deepcopy(y8), 10798)
    flat_off = tp._q38_flat(off)
    assert "trainer.ckpt_keep_full_state" not in flat_off and "keep_full_state" not in rep_off
    assert sorted(flat_off[SC]) == sorted(C.SAVE_CONTENTS) and flat_off["trainer.resume_mode"] == "auto"
    v_off = set(C.evaluate(OmegaConf.create(off), 300, check_paths=False, read_files=False)["violations"])
    want = {"none": {"trainer.ckpt_keep_full_state": "none", SC: ["hf_model"], "trainer.resume_mode": "disable"},
            "latest": {"trainer.ckpt_keep_full_state": "latest"}}
    for mode, changed in want.items():
        cfg, rep = tp.q38_ppo_config(copy.deepcopy(y8), 10798, keep_full_state=mode)
        flat = tp._q38_flat(cfg)
        diff = {k: flat.get(k, "<absent>") for k in set(flat) | set(flat_off)
                if flat.get(k, "<absent>") != flat_off.get(k, "<absent>")}
        assert diff == changed, mode
        assert rep.pop("keep_full_state") == {"mode": mode, "save_contents": flat[SC],
                                              "resume_mode": flat["trainer.resume_mode"]}
        # the report's run_keys_over_recipe lists none's save_contents (the recipe file has the full state); the
        # rest of the report is as without D10
        over = rep.pop("run_keys_over_recipe")
        assert over == ({SC: {"recipe": flat_off[SC], "run": ["hf_model"]}} if mode == "none" else None), mode
        assert rep_off["run_keys_over_recipe"] is None
        assert rep == {k: v for k, v in rep_off.items() if k != "run_keys_over_recipe"}
        # no contract rule fails that does not fail without D10 (env files not read here)
        assert set(C.evaluate(OmegaConf.create(cfg), 300, check_paths=False, read_files=False)["violations"]) == v_off
    with pytest.raises(SystemExit, match="--keep-full-state must be one of"):
        tp.q38_ppo_config(copy.deepcopy(y8), 10798, keep_full_state="all")


_DUMP = """
import json, sys
from pathlib import Path
sys.path[:0] = [sys.argv[1], sys.argv[2]]
import yaml
from data_gen.interiorgs_v10 import training_prep as tp
cfg, rep = tp.q38_ppo_config(yaml.safe_load(Path(sys.argv[3]).read_text()), 10798, default_path=Path(sys.argv[4]))
text = json.dumps([cfg, rep], sort_keys=True, default=str)
for i, tag in ((4, "<verl default>"), (1, "<verl>"), (2, "<tree>")):
    text = text.replace(sys.argv[i], tag)
print(text)
"""


@needs_y8
def test_prep_default_is_the_code_before_d10():
    orig = os.environ.get("D10_ORIG")  # the a2e069ca archive without D10 (k_item7/d10/orig)
    if not orig or not Path(orig, "data_gen").is_dir():
        pytest.skip("D10_ORIG (the code before D10) not given")

    def dump(code: Path) -> str:
        res = subprocess.run([sys.executable, "-I", "-B", "-c", _DUMP, str(SRC / "verl"), str(code), str(Y8),
                              str(tp.Q38_VERL_DEFAULT)], capture_output=True, text=True, env=dict(os.environ))
        assert res.returncode == 0, res.stderr[-2000:]
        return res.stdout

    before, after = dump(Path(orig)), dump(SRC)
    assert len(before) > 10000 and before == after


def test_prep_cli_switch(capsys):
    with work_dir("d10_cli") as tmp:
        out = Path(tmp) / "out"
        args = argparse.Namespace(standard=None, turn_footprint_radius=None, ppo_template="t.yaml", model_type=None,
                                  stack="8b", keep_full_state="none", out=str(out))
        with pytest.raises(SystemExit, match="--keep-full-state is an option of the q38 stack"):
            tp.cmd_rl_config(args)
        assert not out.exists()  # refused before anything is written
    with pytest.raises(SystemExit) as e:
        tp.main(["rl-config", "--help"])
    assert e.value.code == 0
    text = capsys.readouterr().out
    assert "--keep-full-state {latest,none}" in text
