"""q38 (the Qwen3.8-27B rerun line): the checkpoint callback of the V1 trainers (DESIGN_ASYNC 2.1, 2.5.5).

verl's V1 trainer calls ``on_save`` on the driver after each checkpoint (``trainer.checkpoint_callback_class``,
verl/verl/trainer/ppo/checkpoint_callback.py:33-82; call sites TB:1075-1090, after latest_checkpointed_iteration.txt
is written).  ``VagenCheckpointCallback`` then

1. writes ``checkpoint_metadata.json`` and the ``COMPLETE`` marker into the new global_step_<s> folder, atomically and
   only when the actor checkpoint (and its HF export, when save_contents has hf_model) is there, as the 8B trainer
   does before it publishes a checkpoint (RT:2402-2438);
2. keeps every ``trainer.ckpt_keep_every``-th COMPLETE checkpoint and the latest ``trainer.ckpt_keep_latest`` of the
   others, and deletes the other COMPLETE folders (``retained_steps``, the 8B rule of 2026-10-14, IP:58-63);
3. with ``trainer.ckpt_prune_to_hf``, cuts every kept checkpoint but the newest down to ``actor/huggingface`` and
   ``COMPLETE`` (``prune_to_hf``, IP:37-55): the optimizer state, data.pt and the TransferQueue snapshot are needed
   only to resume from the newest one;
4. D10 (gated, off unless ``trainer.ckpt_keep_full_state`` is set; q38/tmp_tests/k_item7/d10/D10_DIFF.md): ``none``
   (runs that never resume) saves only the bf16 HF export (``save_contents [hf_model]`` and ``resume_mode disable``,
   both required here and by the contract), and ``on_save`` cuts every checkpoint, the newest and the endpoint's too,
   to ``actor/huggingface`` before its marker; ``latest`` keeps the full state of the newest checkpoint only: the
   trainer's ``_save_checkpoint`` (vagen/q38/trainer.py) cuts the earlier COMPLETE ones before each save
   (``prune_before_save``), so one full state is on disk at a time, not two.  ``checkpoint_state_problem`` is the
   start-up check (vagen/q38/ppo_v1.py): a ``none`` run refuses a checkpoint folder that already holds global_step
   folders (it would start again from step 0 over them), a ``latest`` run one whose tracker names a folder without
   the full state.  Without the key none of this runs.

Folders without COMPLETE (a save that did not finish) are never touched.  The callback needs
``trainer.max_actor_ckpt_to_keep`` / ``max_critic_ckpt_to_keep`` null (the workers would otherwise delete the
milestones' HF exports themselves, TB:1021-1050) and synchronous saves (with ``async_save`` the hook fires before the
shards are durable, checkpoint_callback.py:49-62).  A pruned folder keeps its ``actor/`` directory, so V1's own clean-up
of step folders without actor/ (TB:996-1003) leaves it alone.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import time
from pathlib import Path
from typing import Iterable, List, Optional, Set

from omegaconf import OmegaConf

from verl.trainer.ppo.checkpoint_callback import CheckpointCallback

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))

COMPLETE = "COMPLETE"
METADATA = "checkpoint_metadata.json"
# D10 (gated, module docstring item 4): the values of trainer.ckpt_keep_full_state, and none's checkpoint contents
KEEP_FULL_STATE = ("latest", "none")
HF_ONLY_CONTENTS = ["hf_model"]


# Copied from vagen/interiorgs_v10_ppo.py:37-55 (IP, commit cee1514a; IP imports the 8B trainer at the top and cannot
# be imported in the q38 environment).  tests/test_trainer.py checks that the two copies stay identical.
def prune_to_hf(folder: Path) -> List[str]:
    """Delete everything in a checkpoint folder except ``actor/huggingface`` and the COMPLETE marker; returns the
    removed paths (relative).  A folder without ``actor/huggingface`` is left alone."""
    folder = Path(folder)
    keep = folder / "actor" / "huggingface"
    if not keep.is_dir():
        return []
    removed = []
    for p in sorted(folder.iterdir()):
        if p.name == "COMPLETE":
            continue
        if p.name == "actor":
            for q in sorted(p.iterdir()):
                if q.name != "huggingface":
                    removed.append(str(q.relative_to(folder)))
                    shutil.rmtree(q, ignore_errors=True) if q.is_dir() else q.unlink(missing_ok=True)
            continue
        removed.append(str(p.relative_to(folder)))
        shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)
    return removed


# Copied from vagen/interiorgs_v10_ppo.py:58-63 (IP, commit cee1514a).
def retained_steps(steps: Iterable[int], keep_every: int, keep_latest: int) -> Set[int]:
    """Checkpoints to keep: every ``keep_every``-th step and the latest ``keep_latest`` of the others."""
    steps = sorted(set(int(s) for s in steps))
    milestones = {s for s in steps if keep_every > 0 and s % keep_every == 0}
    others = [s for s in steps if s not in milestones]
    return milestones | set(others[-keep_latest:] if keep_latest > 0 else [])


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def complete_steps(root: Path) -> dict[int, Path]:
    """step -> folder of the global_step_<s> folders under ``root`` that carry the COMPLETE marker."""
    out = {}
    for folder in Path(root).glob("global_step_*"):
        try:
            step = int(folder.name.split("global_step_")[-1])
        except ValueError:
            continue
        if folder.is_dir() and (folder / COMPLETE).exists():
            out[step] = folder
    return out


# ---- D10 (gated, module docstring item 4) -----------------------------------------------------------------------------


def keep_full_state(config) -> Optional[str]:
    """``trainer.ckpt_keep_full_state``: None when absent or null (off), else one of KEEP_FULL_STATE (any other value
    raises)."""
    mode = OmegaConf.select(config, "trainer.ckpt_keep_full_state", default=None)
    if mode is None:
        return None
    if not isinstance(mode, str) or mode not in KEEP_FULL_STATE:
        raise ValueError(f"q38 checkpoint callback: trainer.ckpt_keep_full_state must be one of {KEEP_FULL_STATE} or "
                         f"null, not {mode!r}")
    return mode


def _ckpt_root(config) -> Optional[Path]:
    """trainer.default_local_dir as V1's _load_checkpoint reads it (relative to the working directory, TB:889-892)."""
    root = OmegaConf.select(config, "trainer.default_local_dir", default=None)
    if not root:
        return None
    root = Path(str(root))
    return root if root.is_absolute() else Path(os.getcwd()) / root


def _step_folders(root: Path) -> List[Path]:
    """The global_step_<int> folders under ``root``, by step (COMPLETE or not)."""
    found = []
    for folder in Path(root).glob("global_step_*"):
        try:
            found.append((int(folder.name.split("global_step_")[-1]), folder))
        except ValueError:
            continue
    return [f for _, f in sorted(found) if f.is_dir()]


def has_full_state(folder: Path) -> bool:
    """A checkpoint a resume can load: the actor's model and optimizer shards (fsdp_checkpoint_manager.py:366-368)."""
    actor = Path(folder) / "actor"
    return any(actor.glob("model_world_size_*_rank_*.pt")) and any(actor.glob("optim_world_size_*_rank_*.pt"))


def prune_before_save(config, step: int) -> dict:
    """``latest``: before the save of ``step``, every earlier COMPLETE checkpoint is cut to its HF export
    (prune_to_hf), so the new save is the only full state on disk (the resume point once its marker is written).
    Returns {step: removed paths}; an empty dict in any other mode (nothing is touched)."""
    if keep_full_state(config) != "latest":
        return {}
    root = _ckpt_root(config)
    pruned = {}
    if root is None or not root.is_dir():
        return pruned
    for s, folder in sorted(complete_steps(root).items()):
        if s < int(step):
            removed = prune_to_hf(folder)
            if removed:
                logger.info(f"[ckpt-d10] before the save of step {step}: {folder} cut to actor/huggingface, "
                            f"removed {removed}")
                pruned[s] = removed
    return pruned


def checkpoint_state_problem(config) -> Optional[str]:
    """The start-up check (vagen/q38/ppo_v1.py, before Ray starts): None when the checkpoint folder fits
    trainer.ckpt_keep_full_state (always None without the key), else why it does not."""
    mode = keep_full_state(config)
    root = _ckpt_root(config)
    if mode is None or root is None or not root.is_dir():
        return None
    folders = _step_folders(root)
    if mode == "none":
        if folders:
            return (f"D10 keep_full_state none: {root} already holds {[f.name for f in folders]}; this run keeps no "
                    f"training state and would start again from step 0 over them (resume_mode disable); moving them "
                    f"aside is the user's decision")
        return None
    tracker = root / "latest_checkpointed_iteration.txt"  # V1 resumes from the folder it names (TB:888-896)
    if OmegaConf.select(config, "trainer.resume_mode", default=None) != "auto" or not tracker.is_file():
        return None
    text = tracker.read_text().strip()
    try:
        step = int(text)
    except ValueError:
        return f"D10 keep_full_state latest: {tracker} holds {text!r}, not a step"
    folder = root / f"global_step_{step}"
    if folder.is_dir() and not has_full_state(folder):
        return (f"D10 keep_full_state latest: {tracker} names {folder}, which has no training state any more (cut to "
                f"its HF export before a save that did not finish); the run cannot resume, the user decides")
    return None


class VagenCheckpointCallback(CheckpointCallback):
    """COMPLETE marker, milestone retention and pruning to HF after every V1 checkpoint (module docstring)."""

    def __init__(self, config=None):
        super().__init__(config=config)
        trainer = config.trainer
        self.keep_every = int(trainer.get("ckpt_keep_every", 0) or 0)
        keep_latest = trainer.get("ckpt_keep_latest", None)
        self.keep_latest = None if keep_latest is None else int(keep_latest)
        self.prune = bool(trainer.get("ckpt_prune_to_hf", False))
        for key in ("max_actor_ckpt_to_keep", "max_critic_ckpt_to_keep"):
            if trainer.get(key, None) is not None:
                raise ValueError(
                    f"q38 checkpoint callback: trainer.{key} must be null (got {trainer.get(key)!r}): the workers would "
                    "delete the kept checkpoints' HF exports themselves (DESIGN 2.5.5)"
                )
        if trainer.get("remove_previous_ckpt_in_save", False):
            raise ValueError("q38 checkpoint callback: trainer.remove_previous_ckpt_in_save must be false")
        actor_ckpt = OmegaConf.select(config, "actor_rollout_ref.actor.checkpoint", default=None) or {}
        if actor_ckpt.get("async_save", False):
            raise ValueError("q38 checkpoint callback: actor checkpoint.async_save must be false")
        self.save_contents = [str(c) for c in (actor_ckpt.get("save_contents", None) or [])]
        # D10 (gated, module docstring item 4): the mode's checkpoint contents and resume mode
        self.keep_full_state = keep_full_state(config)
        if self.keep_full_state == "none":
            resume = trainer.get("resume_mode", None)
            if sorted(self.save_contents) != HF_ONLY_CONTENTS or resume != "disable":
                raise ValueError(f"q38 checkpoint callback: trainer.ckpt_keep_full_state none saves the HF export only "
                                 f"and never resumes: save_contents {HF_ONLY_CONTENTS} and trainer.resume_mode disable, "
                                 f"not {self.save_contents} / {resume!r}")
        elif self.keep_full_state == "latest" and not {"model", "optimizer", "hf_model"} <= set(self.save_contents):
            raise ValueError(f"q38 checkpoint callback: trainer.ckpt_keep_full_state latest resumes from the newest "
                             f"checkpoint: save_contents needs model, optimizer and hf_model, not {self.save_contents}")

    def on_save(self, trainer, global_step: int, checkpoint_dir: str, async_save: bool = False, **kwargs) -> None:
        if async_save:
            raise RuntimeError("q38 checkpoint callback: asynchronous saves are not supported (no COMPLETE marker)")
        folder = Path(checkpoint_dir)
        step = int(global_step)
        if self.keep_full_state == "none":  # D10: the HF export only, from its own save on (before the marker)
            removed = prune_to_hf(folder)
            if removed:
                logger.info(f"[ckpt-d10] {folder}: kept actor/huggingface, removed {removed}")
        self.mark_complete(folder, step, use_critic=bool(getattr(trainer, "use_critic", False)))
        self.rotate(folder, step)

    # ---- 1. the marker ---------------------------------------------------------------------------------------------

    def mark_complete(self, folder: Path, step: int, use_critic: bool = False) -> dict:
        actor = folder / "actor"
        metadata = {
            "global_step": step,
            "experiment_name": str(OmegaConf.select(self.config, "trainer.experiment_name", default="")),
            "actor_path": str(actor),
            "has_actor": actor.is_dir(),
            "has_hf_model": (actor / "huggingface").is_dir(),
            "has_critic": (not use_critic) or (folder / "critic").is_dir(),  # str(Role.Critic), TB:1033
            "has_dataloader_state": (folder / "data.pt").is_file(),
            "has_transfer_queue": (folder / "transfer_queue").exists(),
            "created_unix_time": time.time(),
        }
        needs_hf = "hf_model" in self.save_contents
        if not metadata["has_actor"] or not metadata["has_critic"] or (needs_hf and not metadata["has_hf_model"]):
            raise RuntimeError(f"q38 checkpoint callback: refusing COMPLETE for an incomplete checkpoint: {metadata}")
        _write_atomic(folder / METADATA, json.dumps(metadata, indent=2, sort_keys=True) + "\n")
        _write_atomic(folder / COMPLETE, str(step))  # the 8B marker's content (RT:2434-2438)
        return metadata

    # ---- 2.-3. retention and pruning ----------------------------------------------------------------------------------

    def rotate(self, current: Path, step: int) -> dict:
        """Delete the COMPLETE folders retained_steps does not keep, then prune the kept ones but the newest.  Returns
        {"kept": [...], "removed": [...], "pruned": {step: [paths]}} (also logged)."""
        root = current.parent
        complete = complete_steps(root)
        report = {"kept": sorted(complete), "removed": [], "pruned": {}}
        if self.keep_every <= 0 and self.keep_latest is None:
            keep = set(complete)  # no retention configured: keep every checkpoint
        else:
            keep_latest = len(complete) if self.keep_latest is None else self.keep_latest
            keep = retained_steps(complete, self.keep_every, keep_latest)
        keep.add(step)
        cur = current.resolve()
        for s, folder in sorted(complete.items()):
            if s not in keep and folder.resolve() != cur:
                logger.info(f"[ckpt-rotate] removing checkpoint {folder} (keeping {sorted(keep)})")
                shutil.rmtree(folder, ignore_errors=True)
                report["removed"].append(s)
        if self.prune:
            newest = max([s for s in complete if s in keep] + [step])
            for s, folder in sorted(complete.items()):
                if s in keep and s != newest and folder.resolve() != cur:
                    removed = prune_to_hf(folder)
                    if removed:
                        logger.info(f"[ckpt-rotate] {folder}: kept actor/huggingface, removed {removed}")
                        report["pruned"][s] = removed
        report["kept"] = sorted(s for s in complete if s in keep)
        return report
