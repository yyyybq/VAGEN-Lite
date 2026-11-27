"""The InteriorGS v10 training chain, run unattended (decisions of 2026-10-14, round 6; extended 2026-10-15, round 10).

    nohup python -m data_gen.interiorgs_v10.train_chain run --plan TR/plan.json > TR/chain.log 2>&1 &
    python -m data_gen.interiorgs_v10.train_chain status --dir TR      # or read TR/PROGRESS.md

Steps, each started only after the previous one succeeded:

1. ``check_code``  the cluster checkout is the commit named in the plan (every tracked file) with no local
                   change besides the verl submodule (round 12: and documents under docs/, which other sessions
                   edit in this checkout and training never reads);
2. ``render``      SFT frames, one sco card (pilot_sco.py), every frame of frames.jsonl present afterwards;
3. ``sft_data``    conversations (training_prep sft-records; with "scenes_root" a share of them get an inserted
                   blocked turn) and the LLaMA-Factory data and recipe (scripts/prepare_active_spatial_sft.py,
                   model saved every epoch; "keep_text" keeps the env's text; "sft_epochs" epochs).  With
                   "sft_groups" ({name: trajectory file in sft_dir}) one recipe per group, TR/lf_<name>;
4. ``sft``         Qwen2.5-VL-7B SFT, 8 cards per group (job_sco.py, sco_interiorgs_v10_train.sh sft), the
                   groups' jobs submitted together;
5. ``sft_eval``    round 10, with "eval_sets" ({name: folder with tasks.jsonl}): every epoch checkpoint of every
                   group on every set, one single-card evaluation job each (at most "max_eval_jobs" at a time);
6. ``pick_sft``    round 10: the checkpoint with the highest success on the set "select_by" (ties: the earlier
                   epoch, then the group named first) becomes the RL start model;
7. ``rl_config``   PPO config from that model (training_prep rl-config: a checkpoint every 25 updates; the
                   plan's "rl" options: history_mode, critic_warmup, test_freq, val_tasks, greedy_val);
8. ``rl``          PPO with the dense-score S0 recipe: render service on 1 card + trainer on 8 cards, up to the
                   plan's endpoint;
9. ``rl_extend``   optional (plan "extend_to"): unless validation success at the endpoint is more than 10 points
                   below the best earlier value (``keep_training``, round 8 rule), continue from the latest
                   checkpoint to "extend_to";
10. ``evaluate``   optional (plan "eval": {"dir" or the plan's "eval_sets", "every", "models", "options"}): one
                   single-card evaluation job per RL checkpoint every "every" updates and per extra model, on
                   every set, then the tables (SET/table.md).

Round 11: plan "rl_runs" ({name: {"reward_preset", "rl": {rl-config options}}}) configures and trains several RL
runs from the picked SFT checkpoint at the same time (each its own render service and 8-card trainer, folders
TR/rl_<name> and TR/rl_run_<name>); "evaluate" then evaluates every run's checkpoints (results <name>_<update>).
Plan "eval"."variants" ([{"suffix", "sets", "options", "models"}]) adds evaluation runs with other options (e.g.
sampled: "--samples 4 --temperature 0.8 --top-p 0.92") for the listed models ("sft_pick" = the picked SFT
checkpoint, "rl" = every RL checkpoint, or result names).  While RL runs, PROGRESS.md shows each run's training
success per task family in blocks of 25 updates (from the rollout dumps).  Plan "pool" picks the sco pool of
every job the chain submits (default zoetrope; round 11 moved to h800 when zoetrope was full, the user's call).

Round 11, second part (the user's decisions): the RL tasks must be ones SFT never trained on.  Plan "rl" options
"rows" (a rows.jsonl with reserve rows, sft-frames --include-reserve), "task_pool" ("reserve") and "exclude" (the
depth-check flags) reach rl-config, which also gets the SFT conversations and refuses any overlap.  Every 25
updates PROGRESS.md shows per run the training success (all, per family), the share of tasks whose 4 episodes both
succeed and fail ("mixed"), the total reward per episode, entropy and KL (block_stats).  Plan "rl"."signal_check"
({"at": 25, "success_min", "success_max", "mixed_min"}) checks every run at that update; if any run misses, the
runs are stopped and moved to TR/rl_attempts/, and RL restarts from plan "rl_fallback_model" (once); a second miss
stops the chain.  Plan "eval"."extra_sets" ({name: folder}) are evaluation sets only variants use, and variant
models may name SFT epoch checkpoints ("sft_<group>_e<k>").

Round 11, third part (the optimisation package): plan "rl" options "opt_package" ("p1"), "candidates",
"target_groups", "rollouts" reach rl-config; the 25-update blocks add the tasks dropped (all success / all
failure) and refilled per update, the clip fraction, gradient norm, seconds per update and the share of
unparseable answers.  Plan "rl"."guards" stop a run (only that run; its logs stay, its checkpoints are still
evaluated) on NaN in the trainer's main metrics, KL to the start model above kl_max, the share of unparseable
answers above invalid_max (mean of the last invalid_window updates), or training success below the start (mean
of the first start_updates) by more than success_drop in each of drop_window consecutive updates (guard_reason).
The model line adds "keep_fill_min" (off unless given): a keep run whose fills (filter/keep/filled) average under it
over updates 1-keep_fill_at (default 50) stops; and plan eval "stop_invalid" ({"set", "max"}, off unless given):
each checkpoint is evaluated on that set while the runs train, and a run whose greedy evaluation has more than "max"
unreadable turns stops the same way (stop_invalid_rule, watch_checkpoints).  Plan "suspended_grace_min" (the model
line, 2026-10-27; off unless given): a job sco shows SUSPENDED counts as ended only once the same job has shown it
for that many minutes (suspended_over).  When another user stops a job in a pool, sco marks the jobs waiting there
SUSPENDED for a few seconds and then puts them back (10-27 14:43 and 15:50 on zoetrope); without the switch such a
job counts as ended at once, is deleted and resubmitted, and loses its place in the queue and one of its retries.

Qwen3 main line (the user's decision 99 of 2026-11-01; two guards, off unless given): plan "rl"."guards"
"entropy_max" (with "entropy_window", default 5) stops a run whose actor entropy is above entropy_max in each of the
last entropy_window updates (the user's line: 0.3 in 5); "vision_token_crashes" (N) is the user's rule 91 of
2026-10-29: a run whose trainer ends N times in a row (the user's 2) with the Qwen3-VL image-token crash
(vision_token_crash: a drifted policy writes image placeholder tokens, so the M-RoPE position ids or the image features
no longer match the sequence) is stopped as a guard stops it instead of being resubmitted (vision_crash_stop; every
failed attempt in state "trainer_crashes"); the checkpoints it reached are evaluated.  Plan "qa_eval" (decision 2 甲 of
2026-11-01, off unless given; qa_jobs): the evaluate step also evaluates the named models on EASI benchmarks, one
single-card job a model and benchmark (job script mode qa, data_gen.interiorgs_v10.qa_eval, the model type's Python),
in the same queue as the action evaluations; its "p0" (2026-11-03) adds the P0 line's in-domain QA, one job a model.
The QA RL pilot (the user's instruction of 2026-11-03): a run whose plan rl has "env": "p0_qa" trains on P0 questions
(rl-config by data_gen.interiorgs_v10.qa_rl from rl "rows" / "val_rows", with rl "seed", "candidates",
"target_groups", "response_length", "save_freq"); it needs no render service, so none is submitted and its trainer
finds a placeholder address (renderer_endpoint.txt "none").  It needs plan "rl_runs".  qa_eval "easi_models" /
"p0_models" name the models of each kind (default: "models"); a checkpoint a guard-stopped run never reached is left
out.

Round 12 (the user's decisions): an RL trainer that ends at Ray start-up (STARTUP_FAILURE_MARKERS in its log)
or writes nothing for plan "rl"."startup"."stall_minutes" (default 40) before its first update is deleted and
submitted again, at most "retries" (default 2) times per run (startup_problem; the render service keeps running);
PROGRESS.md lists every resubmission.  Plan "rl" options "standard" (a named configuration of
configs/rl_standards.json; the plan's "ppo_template" is then optional) and "seed" reach rl-config, and a run's
"reward_preset" only when the plan names one.  Plan "eval_only": true runs only check_code and evaluate (the
plan's "eval"."models" and variants on its sets; no RL checkpoints), e.g. to evaluate existing models on a new set.

Round 12 batch (the data-scale curve): plan "sft_records": false skips training_prep sft-records (the SFT folder
already holds the conversation files, e.g. training_prep subsets); "sft_eval_epochs" ([2, 4, ...]) limits the
per-epoch evaluation and the pick to those epochs, "sft_eval_sets" (["val"]) to those sets (the pick is evaluated on
the others with an eval variant of "sft_pick"); "sft_only": true skips the RL steps and evaluates no RL checkpoint.

Round 12 batch: plan "pool": "auto" submits every job to the pool with the fewest waiting jobs at that moment
(job_sco.pick_pool; a run's render service and trainer stay in one pool); the time each job waited for cards is kept
in state["queue"] and shown in PROGRESS.md.

Round 12 batch (the user's rule: any failed job is resubmitted at most twice): plan "retries": N resubmits a failed
job up to N times before the step fails: an RL trainer that ends without its endpoint checkpoint (it resumes from
its latest checkpoint; together with the start-up resubmissions at most N per run), a render service that dies (it
and the trainer are resubmitted), an SFT job (its model folder is moved aside first) and an evaluation job (it goes
on from the results already written).  Every resubmission is kept in state["job_retries"] and shown in PROGRESS.md.

q38 D10 (gated, off unless a run's plan rl has "keep_full_state"; q38/tmp_tests/k_item7/d10/D10_DIFF.md): the value goes
to rl-config as --keep-full-state.  With "none" (the run keeps only the bf16 HF export of its checkpoints and never
resumes) no trainer and no render service is resubmitted once the run has a checkpoint folder (a new trainer would
start again from step 0), and a run with checkpoints but no trainer job is not submitted again: the run ends, with its
record in state["no_resume"], and the step fails as for any run without its endpoint; what happens to the run is the
user's decision.  The start-up resubmissions (before the first update, so before any checkpoint) are as before.
rl-config refuses "none" with an extension (plan rl "extend", plan "extend_to"), without plan "rl_runs" and for the
QA env.

q38 D8 (PREREG_Q38 3.8 D8; gated, off unless plan "endpoint_complete" is true): a checkpoint counts only with its
COMPLETE marker (checkpoints/global_step_N/COMPLETE, vagen.q38.ckpt_callback writes it after the save and the HF
export; ckpt_complete), not with its folder alone, so an interrupted save at the endpoint is not taken for the
endpoint reached.  With the switch: _ppo_runs skips a run at the start, takes it for reached in the poll loop and
leaves it out of the failure list only with its endpoint's COMPLETE (the legacy single run, _ppo, the same); plan eval
"stop_invalid" (watch_checkpoints) waits for a checkpoint's COMPLETE before it evaluates it; evaluate keeps of a
guard-stopped run the checkpoints with COMPLETE and refuses (ChainError, nothing submitted) any other run's planned
checkpoint without it.  The value must be true or false (null: off; check_endpoint_complete_key, rl_config and again
before any PPO submit and evaluate).  rl_extend's validation evaluations (_extend_by_validation) are unchanged.

Round 12 batch (new switches, the user's decision of 2026-10-21: up to 5 start-up resubmissions, and where they
fail): plan "startup_retries_separate": true gives the start-up resubmissions only their own limit (plan "rl"
"startup" "retries"); without it they also count against plan "retries".  Plan "record_nodes": true keeps the
machines (host IPs, sco get-workers) of every RL trainer and render-service job in state["job_hosts"], looked up once
the job has left the queue (a deleted job can no longer be looked up), and puts them in each start-up and failure
resubmission record, so the failures can be counted per machine.

Round 12 batch (RL from the original model): a run whose plan "rl" has "extend": {"to": 600, "vs": 200,
"min_gain": 0.02} is continued from its endpoint checkpoint to "to" when, on the validation set (the evaluation
script; "select_by"), its endpoint checkpoint is the best of its checkpoints and at least min_gain above the one at
"vs" (still rising clearly).  The decision is made once per run in the rl_extend step; evaluate then covers each
run's checkpoints up to its own last update.

Round 12 batch (disk): plan "retain": "best_and_last" deletes, once evaluate is done, every RL checkpoint but the
run's best on the validation set (ties: the earlier) and its last one, and every SFT epoch checkpoint this chain
trained but the picked one (with the final weights in the model folder); nothing outside this chain's folder, and
nothing of a run whose checkpoints are not all evaluated.  What was deleted is kept in state["retained"].

Round 12 batch (cards): plan "rl" "renderer_when_trainer_runs": {"trainer_wait_s": N, "pools": [...]} submits a
run's render service only once its trainer has its cards (a lone render service on a node keeps 8-card jobs off it
while the trainer queues); the trainer waits up to N seconds for the service.  "pools" limits it to trainers in
those pools (where a single card is found quickly); "renderer_pool" puts those services in another pool (the user's
decision of 2026-10-20: zoe-cf-render, job_sco.RENDER_POOLS).  A trainer submitted before the switch keeps its job
and place in the queue (only its launch script gets the wait).

Round 12 batch (submission order, the user's decision of 2026-10-21): plan "rl" "renderer_first": true submits a
run's render service first and its trainer only once the service is up (running, its address written), so eight
cards never wait for one; a failed trainer is resubmitted with the service kept, a service that dies before its
trainer has read the address is resubmitted alone.  It takes precedence over renderer_when_trainer_runs.

Round 12 batch (submission order, the user's decision of 2026-10-30): plan "rl" "renderer_after_trainer":
{"trainer_wait_s": N} submits each run's trainer and right after it its render service, and the next run's trainer
only after that service (ORDER_GAP_S seconds apart: sco keeps create times to the second), so none of the chain's
own trainers queues between an earlier trainer and its service (on
h800, 10-30, with every trainer submitted at once and each service only once its trainer had its cards, four trainers
held 32 cards for hours while their services queued behind the chain's next two trainers and the jobs submitted in
between).  The trainer waits up to N seconds (default 6 hours) for the service's address.  A failed trainer is
resubmitted with its service kept (queued or running, it keeps its place); a service that dies while its trainer
queues, or before the trainer has read its address, is resubmitted alone; one that dies after the trainer has read it
takes the trainer with it and the two go again, trainer first.  renderer_first takes precedence over it, and it over
renderer_when_trainer_runs.

Round 12 batch (render speed): plan "rl" "renderer_workers": N gives a run's render service N worker processes (one
scene each) taking N requests at a time instead of 12, so the scenes of an update stay loaded instead of being read
again from the shared disk for about every second request.  A render service still waiting for its card gets the
new count in its launch script.

Round 12 batch (cards, a new switch, the user's decision of 2026-10-21): plan "rl" "renderer_repack": true (or
{"every_min": 30, "gap_min": 120, "wait_min": 30}) moves a render service held while its trainer queues off a
machine where only such services are left (their neighbours finished), so the machine can take an 8-card job: a new
service is started first and the old one deleted only once the new one runs on a busy machine with the trainer still
waiting (Chain.repack).  PROGRESS.md lists every try.

Round 12 freeze (cards, the user's decision of 2026-10-24): a run's render service may run outside sco, on a machine
already busy with another 8-card job, so the single-card services of queued trainers keep no machine from an 8-card
job.  RUN/renderer_external.json ({"endpoint": "http://HOST:PORT/render", ...}, written when the service is moved
there by hand) marks it: the chain neither submits nor looks up the run's sco render service, but asks the service's
/health every poll; after EXTERNAL_DOWN_CHECKS failed polls in a row the file is set aside
(renderer_external.down-UTC.json, state["external_renderers"]) and the run is treated as one whose render service died
(a new sco service; the trainer is deleted and follows if it had read the dead address).  STOP_RENDERER stops the
service as it stops an sco one (the renderer mode's loop).

Round 12 freeze (the user's decision 3 of 2026-10-22): a run whose plan rl names a standard
(configs/rl_standards.json) gets the standard's chain settings ("chain_defaults": 32 render workers, render service
first, render-service repack, the batch's stop rules with the 10% unreadable-answer line, 5 start-up retries counted
apart) for every setting the plan does not give; the plan's values win, key by key inside "guards" and "startup".

Experiment matrix v2 (branch transition-qa, docs/transition_qa/CHANGES.md section 5; ported to the Qwen3 main line
2026-11-03 for the QA RL pilot's SFT control, the user's OK of that day): plan "sft_lf_dirs" ({group: LLaMA-Factory
folder}) trains a group on a folder built elsewhere: "render" and "sft_data" only check it (train.yaml, its
output_dir <folder>/model, "sft_epochs", one save per epoch); the SFT, its per-epoch evaluation and the pick then use
that folder.  The model it trains from is its train.yaml's model_name_or_path.

q38 (the Qwen3.8-27B rerun line, DESIGN_ASYNC questions 1, 4 and 6, the user's OK of 2026-11-17): plan "eval_cards"
(default 1; job_sco.SPECS) is the cards of every action evaluation job (the evaluate step's and those of eval
"stop_invalid"), 2 for the 27B model: the job script keeps card 0 for the render service and gives vLLM the others
(VAGEN_LITE_EVAL_CARDS).  QA evaluation jobs keep one card (qa_eval runs easi_eval on the first visible card),
unless plan "qa_eval" "cards" gives an EASI benchmark more (qa_jobs; the 27B model's SITE video OOMed on one card);
plan "qa_eval" "no_stack_dump" (2026-11-22, off unless given) runs the EASI benchmarks it names without qa_eval's
stack-dump thread (C0 e5's mmsi_bench and 3dsrbench children died of SIGSEGV during the dump).  The
plan's "model_type" "qwen3_5" (vagen/models/model_types.py) gives the jobs the q38 environment (TRAIN_ENV_ROOT and the
V1 entry module) the way every model type gives its own (job_env); the job script adds the CUDA 13
forward-compatibility libraries by itself on a node whose driver is older than 580.  A failed
prompt group makes the q38 trainer raise (failure_policy "raise", question 1); the chain treats that as any trainer
that ends before its endpoint (resubmitted from its latest checkpoint within plan "retries"), and the reason it keeps
names the failed group (trainer_end_note).  Question 4, warnings only: a running trainer with no new update for
max(stall_warn min_minutes, factor x its recent seconds per update) is listed in PROGRESS.md with the q38 sampler's
own waiting warnings (stall_warning, plan rl "stall_warn"; false turns it off); nothing is stopped.

q38, P1 decisions 7 and 8 (docs/q38/P1_REPORT.md section 6, the user's "其他的按你的推荐来" of 2026-11-20): two more
stop rules of plan "rl"."guards", off unless given, that stop a run as the other guards do.  "host_mem_max_gb" (the
recommended 1600) stops a run once one of its host-memory logs (logs/host_mem_rl-*.jsonl, vagen/q38/host_mem_log.py,
one per trainer job; every q38 config has vagen.host_mem_log.interval_s 10) has recorded the machine's used memory,
MemTotal - MemAvailable, above it (host_mem_reason; the running peak of each file's last sample, so a peak between two
polls counts; not the cgroup's memory.current, which counts the page cache a checkpoint save leaves).  "gen_slow"
({"factor": 3, "baseline": 10, "consecutive": 3, "min_s": 60}) stops a run whose q38 sampler's
filter/step/gen_s_2step_mean is above max(factor x the median of its first "baseline" values, min_s) in each of its
last "consecutive" values after those (gen_slow_reason); the first update of every trainer log (a fresh start's
warm-up, a resumed trainer's batch restored from the checkpoint, about 0 s) is left out, and a resumed trainer's value
of an update replaces the earlier attempt's, so a resume keeps the run's median (user, P2_PREP_REPORT question 1,
2026-11-20: keep the median after a resume, min_s 60).

A failed job or check stops the chain: the step is marked failed with the reason, the jobs are deleted (their
logs stay in the run folders) and nothing further starts.  Finished steps are marked done, so ``run`` again
continues after the last one.  Every minute the chain writes TR/progress.json and TR/PROGRESS.md (current
step, SFT loss, RL success rates).
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
STEPS = ("check_code", "render", "sft_data", "sft", "sft_eval", "pick_sft", "rl_config", "rl", "rl_extend", "evaluate")
STEP_ZH = {"check_code": "核对代码", "render": "渲染 SFT 画面", "sft_data": "SFT 对话和数据", "sft": "SFT（7B）",
           "sft_eval": "SFT 每个 epoch 评测", "pick_sft": "按验证集挑 SFT 检查点", "rl_config": "RL 配置",
           "rl": "RL（S0）", "rl_extend": "RL 续训（验证仍上升时）", "evaluate": "评测"}
CARDS = {"render": "1", "sft": "每组 8", "sft_eval": "每个 1", "rl": "1 + 8", "rl_extend": "1 + 8", "evaluate": "每个模型 1"}
POLL_S = 60.0
IDLE_POLL_S = 300.0  # the model line: plan pool "idle" checks the pools this often while none fits
DEFAULT_MAX_EVAL_JOBS = 10
EVAL_ONLY_STEPS = ("check_code", "evaluate")
RL_STEPS = ("rl_config", "rl", "rl_extend")
# the model line (2026-10-24): plan "rl_start_model" skips these and starts RL from that model (plumbing smokes of a
# new model type's RL path; the formal runs are SFT then RL)
SFT_STEPS = ("render", "sft_data", "sft", "sft_eval", "pick_sft")
# round 12: how a trainer that failed at Ray start-up ends its log (round 11, H800: "The current node timed out
# during startup", after "GCS cannot find the node ... registration may not be complete").  q38 (2026-11-18): the
# same four in the q38 env's Ray 2.58 (ray/_private/node.py:441 "The current node timed out during startup ... some of
# the raylet failed to startup", ray/_private/state.py:161 "Failed to connect to GCS", "GCS cannot find the node" in
# ray/_raylet.so); the V1 trainer's own start-up failures (TransferQueue, the vLLM servers) are not known yet:
# TODO(q38 S0/S5): add their texts once the smokes have shown them
STARTUP_FAILURE_MARKERS = ("timed out during startup", "GCS cannot find the node", "Failed to connect to GCS",
                           "raylet failed to start")
STARTUP_DEFAULTS = {"retries": 2, "stall_minutes": 40}
DEFAULT_EVAL_CARDS = 1  # q38: plan "eval_cards" (2 for the 27B model)
# q38, question 4 (warnings only): plan rl "stall_warn" ({"min_minutes", "factor", "repeat_minutes"} or false)
STALL_WARN_DEFAULTS = {"min_minutes": 60, "factor": 3.0, "repeat_minutes": 60}
# q38, P1 decisions 7 and 8 (stop rules, plan rl guards "host_mem_max_gb" and "gen_slow", off unless given)
HOST_MEM_LOGS = "host_mem_rl-*.jsonl"  # vagen/q38/host_mem_log.py log_path, one file per trainer job
HOST_MEM_TAIL = 262_144  # bytes read from the end of each file (a sample line is about 2 KB)
GEN_SLOW_KEY = "filter/step/gen_s_2step_mean"  # vagen/q38/sampler.py: the mean of this and the last step's wait
GEN_SLOW_DEFAULTS = {"factor": 3.0, "baseline": 10, "consecutive": 3, "min_s": 60.0}
RENDERER_WAIT_S = 6 * 3600  # renderer_when_trainer_runs: how long a trainer waits for its render service
ORDER_GAP_S = 2  # renderer_after_trainer: seconds between the submissions it orders (sco's create time is to the second)
# renderer_repack: minutes between looks at the pools, between two moves of one run's render service, and how long
# the new service may wait for a card
REPACK_DEFAULTS = {"every_min": 30, "gap_min": 120, "wait_min": 30}
NEXT_ENDPOINT = "renderer_endpoint_next.txt"  # the address file of the service a move starts
EXTERNAL_RENDERER = "renderer_external.json"  # a render service run outside sco (the user's decision of 2026-10-24)
EXTERNAL_DOWN_CHECKS = 3  # failed /health polls in a row before an external render service counts as dead
RENDER_JOB, TRAINER_JOB = "interiorgs-v10-renderer-", "interiorgs-v10-rl-"  # sco display names (job_sco.submit)
CARDS_PER_MACHINE = 8
_UPDATE_LINE = re.compile(r"step:\d+ - ")
_LOG_START = re.compile(r"-(\d{8}T\d{6}Z)-")


def now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


class ChainError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Progress readers (pure; tested)
# ---------------------------------------------------------------------------
def sft_progress(model_dir: Path) -> Dict[str, Any]:
    """Latest training and eval loss from LLaMA-Factory's trainer_log.jsonl in the output folder."""
    log = Path(model_dir) / "trainer_log.jsonl"
    out: Dict[str, Any] = {}
    if not log.is_file():
        return out
    for line in log.read_text(errors="ignore").splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        for k in ("current_steps", "total_steps", "epoch", "percentage", "remaining_time"):
            if k in r:
                out[k] = r[k]
        if r.get("loss") is not None:
            out["loss"] = r["loss"]
        if r.get("eval_loss") is not None:
            out["eval_loss"] = r["eval_loss"]
            out["eval_at_step"] = r.get("current_steps")
    return out


_METRIC = re.compile(r"([\w./@-]+):(?:np\.float64\()?(-?[0-9.]+(?:e-?[0-9]+)?)\)?")
# validation success: the mean over the rollouts per val task (4 in rounds 6-8, 1 with greedy validation)
_VAL_KEY = re.compile(r"^val-aux/active_spatial/traj_success/mean@\d+$")
RL_KEYS = {"train_success": "episode/success_rate", "seconds_per_update": "timing_s/step"}


def rl_progress(log_text: str) -> Dict[str, Any]:
    """Per update, from verl's console lines "step:N - key:value - ...": training success (the episode success
    rate of the update's rollouts), validation success (mean over the rollouts per val task) and seconds."""
    per_step: Dict[int, Dict[str, float]] = {}
    for line in log_text.splitlines():
        m = re.search(r"step:(\d+) - (.*)", line)
        if not m:
            continue
        step = int(m.group(1))
        values = dict(_METRIC.findall(m.group(2)))
        row = per_step.setdefault(step, {})
        for name, key in RL_KEYS.items():
            if key in values:
                row[name] = float(values[key])
        for key, value in values.items():
            if _VAL_KEY.match(key):
                row["val_success"] = float(value)
    updates = sorted(s for s in per_step if s > 0)
    val = [(s, per_step[s]["val_success"]) for s in sorted(per_step) if "val_success" in per_step[s]]
    return {"last_update": updates[-1] if updates else 0,
            "train_success_last": per_step[updates[-1]].get("train_success") if updates else None,
            "train_success_mean_last10": (sum(per_step[s].get("train_success", 0.0) for s in updates[-10:])
                                          / max(1, len(updates[-10:]))) if updates else None,
            "seconds_per_update_mean_last10": (sum(per_step[s].get("seconds_per_update", 0.0) for s in updates[-10:])
                                               / max(1, len(updates[-10:]))) if updates else None,
            "val_success": val}


def keep_training(val: Sequence[Sequence[float]], max_drop: float = 0.10) -> Optional[bool]:
    """Continue past the endpoint?  Yes unless the last validation success is more than ``max_drop`` below the
    best earlier value (round 8: 64 val tasks give about +-6 points at 40%, so smaller moves are noise);
    None with < 2 points."""
    if len(val) < 2:
        return None
    ys = [float(v) for _, v in val]
    return bool(ys[-1] >= max(ys[:-1]) - max_drop)


def family_success(rollout_dir: Path, block: int = 25) -> Dict[str, Dict[str, Any]]:
    """Training success per task family in blocks of ``block`` updates, from verl's rollout dumps
    (rollout_data/<update>.jsonl, one row per trajectory with task_type and traj_success):
    {"1-25": {family: {"success": rate, "episodes": n}}, ...}."""
    from collections import defaultdict

    cells: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    for f in Path(rollout_dir).glob("*.jsonl") if Path(rollout_dir).is_dir() else []:
        try:
            step = int(f.stem)
        except ValueError:
            continue
        lo = (step - 1) // block * block + 1
        label = f"{lo}-{lo + block - 1}"
        for line in f.read_text(errors="ignore").splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if "task_type" in r and "traj_success" in r:
                cells[label][str(r["task_type"])].append(float(r["traj_success"]))
    out = {}
    for label in sorted(cells, key=lambda x: int(x.split("-")[0])):
        out[label] = {fam: {"success": round(sum(v) / len(v), 4), "episodes": len(v)}
                      for fam, v in sorted(cells[label].items())}
    return out


BLOCK_LOG_KEYS = {"entropy": "actor/entropy", "kl": "actor/kl_loss", "ppo_kl": "actor/ppo_kl",
                  # round 11, the optimisation package
                  "clip": "actor/pg_clipfrac", "grad_norm": "actor/grad_norm", "seconds": "timing_s/step",
                  "invalid": "transition/invalid_action_rate/mean", "kept": "filter/mixed/kept",
                  "dropped_all_success": "filter/mixed/dropped_all_success",
                  "dropped_all_fail": "filter/mixed/dropped_all_fail", "refilled": "filter/mixed/refilled",
                  "shortfall": "filter/mixed/shortfall"}
GUARD_NAN_KEYS = ("actor/pg_loss", "actor/kl_loss", "actor/entropy", "actor/grad_norm", "actor/ppo_kl",
                  "critic/score/mean", "critic/advantages/max", "critic/advantages/min")


def guard_reason(log_text: str, guards: Dict[str, Any]) -> Optional[str]:
    """Round 11 (the user's stop conditions for the optimisation-package runs), from the trainer's console lines
    "step:N - key:value - ...": a reason to stop the run, or None."""
    per: Dict[int, Dict[str, float]] = {}
    for line in log_text.splitlines():
        m = re.search(r"step:(\d+) - (.*)", line)
        if not m:
            continue
        step, body = int(m.group(1)), m.group(2)
        for key in GUARD_NAN_KEYS:
            if re.search(re.escape(key) + r":(?:np\.float64\()?-?nan\b", body):
                return f"NaN in {key} at update {step}"
        per[step] = {k: float(v) for k, v in _METRIC.findall(body)}
    steps = sorted(s for s in per if s > 0)
    if not steps:
        return None
    kl = per[steps[-1]].get("actor/kl_loss")
    kl_max = float(guards.get("kl_max", 0.2))
    if kl is not None and kl > kl_max:
        return f"KL to the start model {kl:.3f} > {kl_max} at update {steps[-1]}"
    w = int(guards.get("invalid_window", 10))
    inv = [per[s]["transition/invalid_action_rate/mean"] for s in steps[-w:] if "transition/invalid_action_rate/mean" in per[s]]
    inv_max = float(guards.get("invalid_max", 0.05))
    if len(inv) >= w and sum(inv) / len(inv) > inv_max:
        return f"unparseable answers {sum(inv) / len(inv):.3f} > {inv_max} (mean of updates {steps[-w]}-{steps[-1]})"
    succ = [(s, per[s]["episode/success_rate"]) for s in steps if "episode/success_rate" in per[s]]
    n0, nd, drop = int(guards.get("start_updates", 5)), int(guards.get("drop_window", 50)), float(guards.get("success_drop", 0.10))
    if len(succ) >= n0 + nd:
        start = sum(v for _, v in succ[:n0]) / n0
        tail = succ[-nd:]
        if all(v < start - drop for _, v in tail):
            return (f"training success below the start ({start:.3f}, updates 1-{n0}) by more than {drop} in each of "
                    f"updates {tail[0][0]}-{tail[-1][0]}")
    fill_min = guards.get("keep_fill_min")  # the model line (the user's decision 7 of 2026-10-24); off unless given
    if fill_min is not None:
        at = int(guards.get("keep_fill_at", 50))
        fills = [per[s]["filter/keep/filled"] for s in steps if s <= at and "filter/keep/filled" in per[s]]
        if len(fills) >= at and sum(fills) / len(fills) < float(fill_min):
            return (f"keep filled {sum(fills) / len(fills):.2f} all-fail tasks per update < {fill_min} "
                    f"(mean of updates 1-{at})")
    ent_max = guards.get("entropy_max")  # the user's decision 99 of 2026-11-01; off unless given
    if ent_max is not None:
        ew = int(guards.get("entropy_window", 5))
        ent = [(s, per[s]["actor/entropy"]) for s in steps[-ew:] if "actor/entropy" in per[s]]
        if len(ent) >= ew and all(v > float(ent_max) for _, v in ent):
            return (f"entropy above {ent_max} in each of updates {ent[0][0]}-{ent[-1][0]} ("
                    + ", ".join(f"{v:.3f}" for _, v in ent) + ")")
    return None


# q38 (2026-11-18, read in the q38 env): both texts are still what the Qwen3.5 / Qwen3.8 path raises.  The M-RoPE
# assignment is still position_ids[:, b, mask] = llm_positions of shape [3, N] (transformers 5.10.4
# models/qwen3_5/modeling_qwen3_5.py:1395-1397; torch 2.13's libtorch_cpu.so still has "cannot be broadcast to indexing
# result of shape"), and the feature check still raises "Image features and image tokens do not match, tokens: N,
# features: M" as a ValueError (modeling_qwen3_5.py:1475-1478, torch_compilable_check's default error type,
# utils/import_utils.py:1534).  In the q38 trainer the crash should not come at all: verl's vLLM server masks
# <|image_pad|> / <|video_pad|> out of sampling (verl/workers/rollout/vllm_rollout/vllm_async_server.py:499-507,
# workers/rollout/utils.py get_vision_placeholder_token_ids), so rule 91 stays as a net.  With failure_policy "raise",
# an image-token crash in an agent loop (the rope index of verl's AgentLoopWorker, experimental/agent_loop/
# agent_loop.py:1005) ends the trainer through the sampler's "agent loop raised", and the root exception's line above
# it still matches.  TODO(q38 S5): vLLM 0.28's own text for an episode whose prompt and images disagree, and the texts
# the S5 fault injection shows, before rule 91 is relied on in the new stack
VISION_TOKEN_CRASHES = (
    re.compile(r"RuntimeError: shape mismatch: value tensor of shape \[3, \d+\] cannot be broadcast to indexing "
               r"result of shape \[3, \d+\]"),
    re.compile(r"ValueError: Image features and image tokens do not match"))
# q38, question 1: how the q38 trainer ends on a failed prompt group (failure_policy "raise",
# vagen/q38/sampler.py:330 _raise_failures: "q38 sampler: agent loop raised in N prompt group(s): ..."), and the
# sampler's waiting warning (question 4, vagen/q38/sampler.py:378: "q38 sampler: step S has waited E s (threshold T s)
# for draw batch B: ...").  Both as committed in cee1514a; a change of either text there must change these two
# (test_train_chain Q38ChainTest has both texts)
FAILED_GROUP = re.compile(r"q38 sampler: agent loop raised in \d+ prompt group")
SAMPLER_STUCK = re.compile(r"q38 sampler: step \d+ has waited \d+ s")


def vision_token_crash(log_text: str) -> Optional[str]:
    """The user's rule 91 (2026-10-29): the crash a drifted Qwen3-VL run's trainer ends with once its generated text
    holds image placeholder tokens -- the three rows of M-RoPE position ids no longer fit the sequence (qw3s0k2 five
    times, qw3c3v4 at 20:41), or the image features no longer fit the image tokens (qw3c3v4 at 20:59); the two count
    as one kind.  The last such line of a trainer log, or None."""
    found = None
    for line in log_text.splitlines():
        if any(p.search(line) for p in VISION_TOKEN_CRASHES):
            found = line.strip()
    return found[:200] if found else None


def trainer_end_note(log_text: str) -> Optional[str]:
    """q38, question 1: why a trainer log ended, for the resubmission record -- the q38 sampler's failed prompt group
    ("failed group: ...", the last such line) or the image-token crash of rule 91 ("image-token crash: ..."); None
    otherwise.  Only a note: the trainer is handled as any trainer that ends before its endpoint."""
    found = None
    for line in log_text.splitlines():
        if FAILED_GROUP.search(line):
            found = line.strip()
    if found:
        return "failed group: " + found[found.find("q38 sampler:"):][:200]
    crash = vision_token_crash(log_text)
    return f"image-token crash: {crash}" if crash else None


def sampler_stuck(log_text: str) -> Tuple[int, Optional[str]]:
    """q38, question 4: (how many, the last) of the q38 sampler's waiting warnings in a trainer log."""
    lines = [line.strip() for line in log_text.splitlines() if SAMPLER_STUCK.search(line)]
    return len(lines), (lines[-1][lines[-1].find("q38 sampler:"):][:240] if lines else None)


def stall_warning(last_update: int, quiet_s: float, seconds_per_update: Optional[float],
                  settings: Dict[str, Any]) -> Optional[str]:
    """q38, question 4 (warnings only, the user's OK of 2026-11-17: no timeout, no new stop rule): a running trainer
    that has written no new update for max(min_minutes, factor x its recent seconds per update), after its first
    update (before it, startup_problem watches the silence), or None."""
    if last_update < 1:
        return None
    limit = max(float(settings["min_minutes"]) * 60, float(settings["factor"]) * float(seconds_per_update or 0.0))
    if quiet_s < limit:
        return None
    return (f"no new update for {quiet_s / 60:.0f} minutes after update {last_update} "
            f"(warning line {limit / 60:.0f} minutes)")


def read_tail(path: Path, size: int = 2_000_000) -> str:
    """The last ``size`` bytes of a (trainer) log as text."""
    with open(path, "rb") as f:
        f.seek(0, 2)
        f.seek(max(0, f.tell() - size))
        return f.read().decode(errors="ignore")


def host_mem_peak(log_dir: Path, tail: int = HOST_MEM_TAIL) -> Optional[Tuple[float, str, str]]:
    """q38, P1 decision 7: (GB, its UTC, the file) of the highest machine-wide used memory (MemTotal - MemAvailable)
    any of a run's host-memory logs has recorded: each file's last complete sample carries the trainer job's running
    peak (vagen/q38/host_mem_log.py HostMemLogger.peak); a sample without it counts with its own value.  A half-written
    last line and the logger's error lines are skipped.  None without such a sample."""
    best: Optional[Tuple[float, str, str]] = None
    for path in sorted(Path(log_dir).glob(HOST_MEM_LOGS)):
        try:
            text = read_tail(path, tail)
        except OSError:
            continue
        for line in reversed(text.splitlines()):
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if not isinstance(rec, dict):
                continue
            peak = rec.get("peak") if isinstance(rec.get("peak"), dict) else {}
            used, utc = peak.get("used_gb"), peak.get("used_utc")
            if used is None:
                used, utc = (rec.get("mem") or {}).get("used_gb"), rec.get("utc")
            if used is None:
                continue
            if best is None or float(used) > best[0]:
                best = (float(used), str(utc), path.name)
            break
    return best


def host_mem_reason(log_dir: Path, guards: Dict[str, Any]) -> Optional[str]:
    """q38, P1 decision 7 (plan rl guards "host_mem_max_gb", off unless given): a reason to stop the run once the
    machine's used memory went above the line, or None."""
    limit = guards.get("host_mem_max_gb")
    if limit is None:
        return None
    peak = host_mem_peak(log_dir)
    if peak is None or peak[0] <= float(limit):
        return None
    return (f"host memory used {peak[0]:.0f} GB > {float(limit):g} GB (MemTotal - MemAvailable, at {peak[1]}, "
            f"{peak[2]})")


def gen_wait_series(log_texts: Sequence[str]) -> List[Tuple[int, float]]:
    """q38, P1 decision 8: [(update, filter/step/gen_s_2step_mean)] of a run's trainer logs (one text per trainer job,
    in order), by update.  The first update of each log is left out (a fresh start's warm-up generation; a resumed
    trainer's first update trains the batch restored from the checkpoint, its wait about 0 s), also the earlier
    attempts' value of that update; a later log's value of an update replaces an earlier one's."""
    values: Dict[int, float] = {}
    for text in log_texts:
        own: Dict[int, float] = {}
        for line in text.splitlines():
            m = re.search(r"step:(\d+) - (.*)", line)
            if not m:
                continue
            value = dict(_METRIC.findall(m.group(2))).get(GEN_SLOW_KEY)
            if value is not None:
                own[int(m.group(1))] = float(value)
        if not own:
            continue
        first = min(own)
        values.pop(first, None)
        values.update({s: v for s, v in own.items() if s != first})
    return sorted(values.items())


def gen_slow_reason(log_texts: Sequence[str], guards: Dict[str, Any]) -> Optional[str]:
    """q38, P1 decision 8 (plan rl guards "gen_slow", off unless given; true = GEN_SLOW_DEFAULTS): a reason to stop the
    run when each of the last "consecutive" values of gen_wait_series after the first "baseline" ones is above
    max(factor x the median of those first ones, min_s), or None."""
    opt = guards.get("gen_slow")
    if not opt:
        return None
    s = {**GEN_SLOW_DEFAULTS, **(opt if isinstance(opt, dict) else {})}
    n0, nc = int(s["baseline"]), int(s["consecutive"])
    series = gen_wait_series(log_texts)
    if n0 < 1 or nc < 1 or len(series) < n0 + nc:
        return None
    base = series[:n0]
    median = statistics.median(v for _, v in base)
    line = max(float(s["factor"]) * median, float(s["min_s"]))
    tail = series[n0:][-nc:]
    if not all(v > line for _, v in tail):
        return None
    return (f"generation wait {GEN_SLOW_KEY} above {line:.1f} s ({float(s['factor']):g} x the median {median:.1f} s "
            f"of updates {base[0][0]}-{base[-1][0]}) in each of updates {tail[0][0]}-{tail[-1][0]} ("
            + ", ".join(f"{v:.1f}" for _, v in tail) + ")")


def block_stats(rollout_dir: Path, log_text: str = "", block: int = 25) -> Dict[str, Dict[str, Any]]:
    """Round 11, per block of ``block`` updates, from verl's rollout dumps (rollout_data/<update>.jsonl, one row per
    episode) and the trainer's console log: training success (all and per family), the share of tasks whose episodes
    in one update both succeed and fail ("mixed_share": the tasks a comparison within the group can learn from; a
    task is its scene and its gts within one update), the total reward per episode ("reward_mean", the dumps' score)
    and the means of the actor's entropy, its KL to the start model (actor/kl_loss) and the policy change per update
    (actor/ppo_kl).  {"1-25": {"updates", "episodes", "tasks", "success", "mixed_share", "reward_mean", "entropy",
    "kl", "ppo_kl", "families": {family: {"success", "episodes"}}}}."""
    from collections import defaultdict

    def label(step: int) -> str:
        lo = (step - 1) // block * block + 1
        return f"{lo}-{lo + block - 1}"

    eps: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    steps: Dict[str, set] = defaultdict(set)
    for f in Path(rollout_dir).glob("*.jsonl") if Path(rollout_dir).is_dir() else []:
        try:
            step = int(f.stem)
        except ValueError:
            continue
        for line in f.read_text(errors="ignore").splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if "traj_success" not in r:
                continue
            steps[label(step)].add(step)
            eps[label(step)].append({"step": step, "success": float(bool(r["traj_success"])),
                                     "score": float(r.get("score") or 0.0), "family": str(r.get("task_type")),
                                     "task": r.get("task_id") or (r.get("scene_id"), json.dumps(r.get("gts"), sort_keys=True))})
    logged: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    for line in log_text.splitlines():
        m = re.search(r"step:(\d+) - (.*)", line)
        if not m:
            continue
        values = dict(_METRIC.findall(m.group(2)))
        for name, key in BLOCK_LOG_KEYS.items():
            if key in values:
                logged[label(int(m.group(1)))][name].append(float(values[key]))
    out = {}
    for lab in sorted(eps, key=lambda x: int(x.split("-")[0])):
        rows = eps[lab]
        groups: Dict[Any, List[float]] = defaultdict(list)
        fams: Dict[str, List[float]] = defaultdict(list)
        for e in rows:
            groups[(e["step"], e["task"] if isinstance(e["task"], str) else tuple(e["task"]))].append(e["success"])
            fams[e["family"]].append(e["success"])
        mixed = sum(1 for v in groups.values() if 0 < sum(v) < len(v))
        mean = lambda v: round(sum(v) / len(v), 4) if v else None  # noqa: E731
        out[lab] = {"updates": len(steps[lab]), "episodes": len(rows), "tasks": len(groups),
                    "success": mean([e["success"] for e in rows]), "mixed_share": round(mixed / len(groups), 4),
                    "reward_mean": mean([e["score"] for e in rows]),
                    **{k: mean(logged[lab].get(k, [])) for k in BLOCK_LOG_KEYS},
                    "families": {f: {"success": mean(v), "episodes": len(v)} for f, v in sorted(fams.items())}}
    return out


def startup_problem(log_text: str, state: Optional[str], finished: bool, quiet_s: Optional[float],
                    stall_s: float) -> Optional[str]:
    """Round 12 (the user's decision 5): why a trainer job needs resubmitting, or None.  Only before its first
    update: the job ended (not SUCCEEDED) with a Ray start-up failure in its log, or it is running and its log has
    not grown for ``stall_s`` seconds (``quiet_s``)."""
    if _UPDATE_LINE.search(log_text):
        return None
    if finished:
        if state == "SUCCEEDED":
            return None
        marker = next((m for m in STARTUP_FAILURE_MARKERS if m in log_text), None)
        return f"ended {state} at Ray start-up ({marker})" if marker else None
    if quiet_s is not None and quiet_s >= stall_s:
        return f"no output for {quiet_s / 60:.0f} minutes before the first update"
    return None


def job_logs(run_dir: Path, prefix: str, since_utc: Optional[str]) -> List[Path]:
    """The logs of one job (logs/<prefix>-<start UTC>-<id>-worker-0.log) started after its submission at
    ``since_utc`` (two minutes of clock slack); all of them when the submission time is unknown."""
    d = run_dir / "logs"
    if not d.is_dir():
        return []
    t0 = (datetime.datetime.fromisoformat(since_utc).timestamp() - 120) if since_utc else None
    out = []
    for p in sorted(d.glob(f"{prefix}-*.log")):
        m = _LOG_START.search(p.name)
        if t0 is not None and m and datetime.datetime.strptime(m.group(1), "%Y%m%dT%H%M%SZ").replace(
                tzinfo=datetime.timezone.utc).timestamp() < t0:
            continue
        out.append(p)
    return out


def code_changes(porcelain: Sequence[str]) -> Tuple[List[str], List[str]]:
    """(changes that matter, ignored changes) of ``git status --porcelain`` lines.  Ignored: the verl submodule
    pointer and, round 12, files under docs/ (other sessions edit their documents in this checkout; training and
    evaluation never read them)."""
    changed, ignored = [], []
    for line in porcelain:
        path = line[3:].strip().strip('"')
        if line.strip() == "M verl":
            continue
        (ignored if path.startswith("docs/") and " -> " not in path else changed).append(line)
    return changed, ignored


def drop_partial_line(path: Path) -> None:
    """A results.jsonl whose last line was cut off by a dying job loses that line (the rerun redoes the task)."""
    if not path.is_file():
        return
    text = path.read_text()
    if text and not text.endswith("\n"):
        path.write_text(text[: text.rfind("\n") + 1])


class SignalCheckFailed(Exception):
    """An RL run missed the signal check (plan "rl"."signal_check")."""


def epoch_checkpoints(model_dir: Path) -> List[Tuple[int, Path]]:
    """(epoch number, folder) of the per-epoch checkpoints LLaMA-Factory left in the model folder
    (checkpoint-<step>, one per epoch with save_strategy epoch), in training order."""
    found = []
    for p in Path(model_dir).glob("checkpoint-*"):
        try:
            found.append((int(p.name.split("-")[-1]), p))
        except ValueError:
            continue
    return [(k + 1, p) for k, (_, p) in enumerate(sorted(found))]


def success_rate(results: Path) -> Optional[float]:
    """The success rate of an evaluation result folder (results.jsonl), None without complete results."""
    if not (results / "done.json").is_file() or not (results / "results.jsonl").is_file():
        return None
    from .evaluation import metrics

    rows = [json.loads(l) for l in (results / "results.jsonl").read_text().splitlines() if l.strip()]
    return float(metrics(rows)["success"]) if rows else None


def external_renderer(run_dir: Path) -> Optional[Dict[str, Any]]:
    """Round 12 freeze (the user's decision of 2026-10-24): the run's render service outside sco
    (RUN/renderer_external.json), or None."""
    f = run_dir / EXTERNAL_RENDERER
    try:
        info = json.loads(f.read_text()) if f.is_file() else None
    except (OSError, ValueError):
        return None
    return info if isinstance(info, dict) and info.get("endpoint") else None


def renderer_healthy(endpoint: str, timeout: float = 5.0) -> bool:
    """Whether a render service answers its /health (endpoint: the address file's http://HOST:PORT/render)."""
    import urllib.request

    url = endpoint.strip()
    url = (url[: -len("/render")] if url.endswith("/render") else url.rstrip("/")) + "/health"
    direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # the login node's proxy refuses (403)
    try:
        with direct.open(url, timeout=timeout):
            return True
    except Exception:  # refused, timed out, an HTTP error: not answering
        return False


def result_metrics(results: Path) -> Optional[Dict[str, Any]]:
    """evaluation.metrics of a complete result folder, None without complete results."""
    if not (results / "done.json").is_file() or not (results / "results.jsonl").is_file():
        return None
    from .evaluation import metrics

    rows = [json.loads(l) for l in (results / "results.jsonl").read_text().splitlines() if l.strip()]
    return metrics(rows) if rows else None


def stranded_hosts(view: Dict[str, Any]) -> List[str]:
    """Round 12 batch (renderer_repack): the machines of a pool view (job_sco.pool_view) whose every job is an RL
    render service whose trainer still waits for cards: moving those services would free the whole machine."""
    waiting = set(view.get("waiting") or [])
    return sorted(h for h, jobs in (view.get("hosts") or {}).items()
                  if jobs and all(j["name"].startswith(RENDER_JOB) and TRAINER_JOB + j["name"][len(RENDER_JOB):] in waiting
                                  for j in jobs))


def repack_room(view: Dict[str, Any], host: str) -> Dict[str, int]:
    """{machine: free cards} of the pool's other machines that are in use but not full and not stranded themselves:
    where a moved render service should go (the scheduler puts a one-card job on a busy machine with room)."""
    stranded = set(stranded_hosts(view))
    room = {}
    for h, jobs in (view.get("hosts") or {}).items():
        used = sum(int(j["cards"]) for j in jobs)
        if h != host and h not in stranded and 0 < used < CARDS_PER_MACHINE:
            room[h] = CARDS_PER_MACHINE - used
    return room


def job_machines(job_id: str) -> List[str]:
    """Round 12 batch (plan "record_nodes"): the machines (host IPs) of a job's workers (job_sco.job_hosts, from sco
    get-workers; a pod IP does not identify the machine); [] when the job is gone or not placed yet."""
    from . import job_sco

    hosts: List[str] = []
    for _, host in job_sco.job_hosts(job_id):
        if host not in hosts:
            hosts.append(host)
    return hosts


def pick_best(scores: Dict[str, Optional[float]], order: Sequence[str]) -> Optional[str]:
    """The name with the highest score; ties go to the name earlier in ``order`` (earlier epoch, first group)."""
    ranked = [n for n in order if scores.get(n) is not None]
    if not ranked:
        return None
    return max(ranked, key=lambda n: (scores[n], -order.index(n)))


def standard_chain_defaults(plan: Dict[str, Any]) -> Dict[str, Any]:
    """The standard's chain settings (training_prep.load_chain_defaults) when the plan's rl or a run's rl names a
    standard, else {} (round 12 freeze, the user's decision 3 of 2026-10-22)."""
    named = [(plan.get("rl") or {}).get("standard")] + [((spec or {}).get("rl") or {}).get("standard")
                                                         for spec in (plan.get("rl_runs") or {}).values()]
    if not any(named):
        return {}
    from .training_prep import load_chain_defaults

    return load_chain_defaults()


def with_chain_defaults(rl: Dict[str, Any], defaults: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """A run's rl settings with the standard's chain settings under them, when the run names a standard: a missing
    setting takes the default; "guards" and "startup" are filled key by key."""
    if not defaults or not rl.get("standard"):
        return rl
    out = dict(rl)
    for key, value in defaults.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = {**value, **out[key]}
        elif key not in out:
            out[key] = value
    return out


def eval_options_for(options: Sequence[str], format_example: Optional[str], lenient_parse: bool = False) -> List[str]:
    """The evaluation options for a model that trained with ``format_example`` (round 12 freeze, the user's 3.1.1):
    --format-example is added unless it is the template's placeholder text; a plan option naming another one is
    refused (a model is evaluated with the format text it trained with).  ``lenient_parse`` (3.1.2): a model that
    trained with the env's lenient reading is evaluated with it (--lenient-parse)."""
    opts = list(options)
    if lenient_parse and "--lenient-parse" not in opts:
        opts.append("--lenient-parse")
    if "--format-example" in opts:
        given = opts[opts.index("--format-example") + 1]
        if format_example and given != format_example:
            raise ChainError(f"the evaluation options give --format-example {given}, the model trained with "
                             f"{format_example}")
        return opts
    if format_example and format_example != "placeholder":
        opts += ["--format-example", format_example]
    return opts


# ---------------------------------------------------------------------------
# The chain
# ---------------------------------------------------------------------------
class Chain:
    def __init__(self, plan: Dict[str, Any], sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.time) -> None:
        self.plan = plan
        self.clock = clock
        self.tr = Path(plan["tr"])
        self.sft_dir = Path(plan["sft_dir"])
        self.state_path = self.tr / "progress.json"
        self.sleep = sleep
        self.state: Dict[str, Any] = (json.loads(self.state_path.read_text()) if self.state_path.exists() else
                                      {"plan": plan, "steps": {}})
        for s in STEPS:  # progress files written before a step existed
            self.state["steps"].setdefault(s, {"state": "pending"})
        # round 12 freeze: the standard's chain settings, under the plan's own values
        self.chain_defaults = standard_chain_defaults(plan)
        for key, value in (self.chain_defaults.get("plan") or {}).items():
            self.plan.setdefault(key, value)

    # -------------------------------------------------------------- plan views
    def sft_groups(self) -> Dict[str, str]:
        """{group name: trajectory file in sft_dir}; the single legacy group is {"": "sft_trajectories.jsonl"}."""
        groups = self.plan.get("sft_groups")
        return dict(groups) if groups else {"": "sft_trajectories.jsonl"}

    def lf_dir(self, group: str) -> Path:
        given = (self.plan.get("sft_lf_dirs") or {}).get(group)  # matrix v2: a folder built elsewhere
        if given:
            return Path(given)
        return self.tr / (f"lf_{group}" if group else "lf")

    def lf_given(self) -> bool:
        """Matrix v2: every SFT group trains on a LLaMA-Factory folder named in plan "sft_lf_dirs"."""
        given = self.plan.get("sft_lf_dirs") or {}
        return bool(given) and all(g in given for g in self.sft_groups())

    def check_lf_dir(self, group: str) -> Dict[str, Any]:
        """A folder of plan "sft_lf_dirs" trains as the chain would: train.yaml present, its output_dir is
        <folder>/model (where the per-epoch evaluation and the pick look), the plan's epochs, one save per epoch."""
        import yaml

        lf = self.lf_dir(group)
        if not (lf / "train.yaml").is_file():
            raise ChainError(f"sft_lf_dirs: no train.yaml in {lf}")
        cfg = yaml.safe_load((lf / "train.yaml").read_text())
        if Path(str(cfg.get("output_dir"))).resolve() != (lf / "model").resolve():
            raise ChainError(f"sft_lf_dirs: {lf}/train.yaml writes to {cfg.get('output_dir')}, not {lf / 'model'}")
        if self.plan.get("sft_epochs") is not None and float(cfg.get("num_train_epochs", -1)) != float(self.plan["sft_epochs"]):
            raise ChainError(f"sft_lf_dirs: {lf} trains {cfg.get('num_train_epochs')} epochs, the plan {self.plan['sft_epochs']}")
        if cfg.get("save_strategy") != "epoch":
            raise ChainError(f"sft_lf_dirs: {lf} does not save every epoch (save_strategy {cfg.get('save_strategy')})")
        return {"dir": str(lf), "epochs": cfg.get("num_train_epochs"), "datasets": cfg.get("dataset")}

    def eval_sets(self) -> Dict[str, Path]:
        sets = self.plan.get("eval_sets")
        if sets:
            return {k: Path(v) for k, v in sets.items()}
        ev = self.plan.get("eval") or {}
        return {"eval": Path(ev["dir"])} if ev.get("dir") else {}

    def rl_runs(self) -> Dict[str, Dict[str, Any]]:
        """{name: {"rl_dir", "run_dir", "reward_preset", "rl"}}; the single legacy run is named "" (TR/rl, TR/rl_run)."""
        runs = self.plan.get("rl_runs")
        if not runs:
            return {"": {"rl_dir": self.tr / "rl", "run_dir": self.tr / "rl_run", "reward_preset": "S0",
                         "rl": with_chain_defaults(dict(self.plan.get("rl") or {}), self.chain_defaults.get("rl"))}}
        return {name: {"rl_dir": self.tr / f"rl_{name}", "run_dir": self.tr / f"rl_run_{name}",
                       "reward_preset": spec.get("reward_preset"),  # None: rl-config's default or the standard's
                       "rl": with_chain_defaults({**dict(self.plan.get("rl") or {}), **dict(spec.get("rl") or {})},
                                                 self.chain_defaults.get("rl"))}
                for name, spec in runs.items()}

    def sft_model(self) -> Path:
        """The RL start model: the fallback after a missed signal check, else the plan's "rl_start_model" (the model
        line's plumbing smokes), else the picked SFT checkpoint, else the (single) final SFT model."""
        if self.state.get("rl_model_override"):
            return Path(self.state["rl_model_override"])
        if self.plan.get("rl_start_model"):
            return Path(self.plan["rl_start_model"])
        decision = self.state["steps"].get("pick_sft", {}).get("decision") or {}
        if decision.get("model"):
            return Path(decision["model"])
        return self.lf_dir("") / "model"

    def job_pool(self, key: Optional[str] = None, cards: int = 8) -> Optional[str]:
        """The pool for a new job: the plan's, or with "auto" the one with the fewest waiting jobs now (round 12
        batch); with a ``key`` (an RL run) the first choice is kept, so its render service and trainer share it.
        The model line (2026-10-24, the user's rule: only idle machines, after the main line): "idle" waits until a
        pool has no main-line job waiting, the pause file is absent and, for ``cards`` 8 (and any RL run's first job),
        an idle machine -- for one card a machine with free cards (``idle_pool``).  The model line (2026-10-25, the
        user's "开始排队吧"): "queue" queues at once, as "auto", but only while the pause file is absent
        (``queue_pool``).  The model line (2026-10-26, the user's rule 1.3, a new switch): plan "run_pools" ({RL run
        name: pool}) puts that run's trainer and render service in the named pool (the arms spread over both pools),
        after the pause file is gone; every other job as before."""
        fixed = (self.plan.get("run_pools") or {}).get(key) if key is not None else None
        if fixed:
            self.wait_pause()
            return fixed
        pool = self.plan.get("pool")
        if pool not in ("auto", "idle", "queue"):
            return pool
        from . import job_sco

        chosen = self.state.setdefault("run_pools", {})
        if key is not None and key in chosen:
            return chosen[key]
        if pool == "auto":
            pool = job_sco.pick_pool()
        elif pool == "queue":
            pool = self.queue_pool()
        else:
            pool = self.idle_pool(8 if key is not None else cards)
        if key is not None:
            chosen[key] = pool
        return pool

    def queue_pool(self) -> str:
        """Plan pool "queue": job_sco.pick_pool once the pause file is absent (polled every IDLE_POLL_S; the wait is
        shown in the progress file)."""
        from . import job_sco

        self.wait_pause()
        return job_sco.pick_pool()

    def suspended_over(self, st: Dict[str, Any]) -> bool:
        """Whether a job counts as ended by being SUSPENDED: at once, or with plan "suspended_grace_min" only once the
        same job has shown SUSPENDED for that many minutes (state["suspended_seen"]: job id -> first seen, dropped
        when the job shows anything else)."""
        job, seen = st.get("job_id"), self.state.setdefault("suspended_seen", {})
        if st.get("state") != "SUSPENDED":
            seen.pop(job, None)
            return False
        grace = self.plan.get("suspended_grace_min")
        if grace is None:
            return True
        first = seen.setdefault(job, time.time())
        return time.time() - first >= 60 * float(grace)

    def job_gone(self, st: Dict[str, Any]) -> bool:
        """A job that finished, was deleted (NOT_FOUND) or stays SUSPENDED (suspended_over)."""
        return bool(st.get("finished")) or st.get("state") == "NOT_FOUND" or self.suspended_over(st)

    def wait_pause(self) -> None:
        """Wait while the main line's pause file exists (polled every IDLE_POLL_S; shown in the progress file)."""
        from model_matrix import sco_view

        while sco_view.PAUSE.exists():
            self.state["idle_pool_wait"] = {"since": (self.state.get("idle_pool_wait") or {}).get("since") or now(),
                                            "pause_file": True, "checked": now()}
            self.save()
            self.sleep(IDLE_POLL_S)
        self.state["idle_pool_wait"] = None

    def idle_pool(self, cards: int) -> str:
        """Plan pool "idle": the pool with the most idle machines (model_matrix.sco_view's estimate) among those
        with no main-line job waiting and room for ``cards``, polled every IDLE_POLL_S while there is none or the
        pause file exists; the wait is shown in the progress file."""
        from model_matrix import sco_view

        while True:
            views = [] if sco_view.PAUSE.exists() else [sco_view.view(p) for p in sco_view.job_sco.POOLS]
            fit = [v for v in views if sco_view.fits(v, cards)]
            if fit:
                best = max(fit, key=lambda v: (v["idle_estimate"] or 0, v["machines_with_free_cards"]))
                self.state["idle_pool_wait"] = None
                return best["pool"]
            self.state["idle_pool_wait"] = {"since": (self.state.get("idle_pool_wait") or {}).get("since") or now(),
                                            "cards": cards, "pause_file": sco_view.PAUSE.exists(),
                                            "pools": views, "checked": now()}
            self.save()
            self.sleep(IDLE_POLL_S)

    def take_retry(self, key: str, what: str, job_id: Optional[str], reason: str, used: int = 0,
                   hosts: Optional[List[str]] = None) -> bool:
        """Round 12 batch: whether a failed job may be resubmitted (plan "retries" minus earlier ones for ``key`` and
        ``used`` others, e.g. a run's start-up resubmissions); if so, the resubmission is recorded (with the
        machines the job ran on, when known: plan "record_nodes")."""
        budget = int(self.plan.get("retries", 0) or 0)
        rec = self.state.setdefault("job_retries", {}).setdefault(key, [])
        if len(rec) + used >= budget:
            return False
        rec.append({"utc": now(), "what": what, "job_id": job_id, "reason": reason, **({"hosts": hosts} if hosts else {})})
        self.save()
        return True

    def endpoint_done(self, run_dir: Path, endpoint: int) -> Optional[Path]:
        """Plan "endpoint_race_fix" (q38, the user's request of 2026-11-21; off unless true): the COMPLETE marker of
        a run's endpoint checkpoint (vagen.q38.ckpt_callback writes it after the save and its HF export, so the
        checkpoint is whole), else None; always None without the switch.  _ppo_runs takes a run with it for finished:
        no trainer, render-service or start-up resubmission and no guard stop; it ends (STOP_RENDERER, the step's
        clean-up deletes its jobs) at the first poll that shows its trainer ended, or "endpoint_race_grace_min"
        minutes (default 15) after the marker if sco still shows the trainer.  Without the switch, at the endpoint
        the render service's normal end (the trainer's job touches STOP_RENDERER after exit 0) could be taken for a
        dead service while sco still showed the finished trainer running, and the finished run was resubmitted
        (q38-main-rl/s20261019, q38s0s1, 2026-11-21 18:01:01Z)."""
        if not self.plan.get("endpoint_race_fix"):
            return None
        marker = run_dir / "checkpoints" / f"global_step_{endpoint}" / "COMPLETE"
        return marker if marker.is_file() else None

    def ckpt_complete(self, run_dir: Path, step: int) -> bool:
        """q38 D8 (PREREG_Q38 3.8 D8; plan "endpoint_complete", off unless true): whether the checkpoint of ``step``
        counts -- with the switch only with its COMPLETE marker (vagen.q38.ckpt_callback writes it after the save and
        its HF export), without it, as before, when its global_step folder exists."""
        ck = run_dir / "checkpoints" / f"global_step_{step}"
        if self.plan.get("endpoint_complete"):
            return (ck / "COMPLETE").is_file()
        return ck.is_dir()

    def check_endpoint_complete_key(self) -> None:
        """q38 D8 (plan "endpoint_complete"): read by truthiness (ckpt_complete), so a string such as "false" would
        switch it on; when given and not null it must be true or false.  Absent or null: off, no-op."""
        value = self.plan.get("endpoint_complete")
        if value is not None and not isinstance(value, bool):
            raise ChainError(f"plan endpoint_complete must be true or false, not {value!r}: the chain reads it by "
                             "truthiness (Chain.ckpt_complete), so a string such as \"false\" would switch it on")

    def no_resume_reason(self, run: Dict[str, Any]) -> Optional[str]:
        """q38 D10 (plan rl "keep_full_state", off unless set): with "none" the run keeps no training state, so once its
        checkpoint folder holds a global_step folder a resubmitted trainer would start again from step 0 over it (and
        vagen.q38.ppo_v1 refuses to start); the reason not to resubmit it or submit it again, else None.  Always None
        without the key and with "latest" (that run resumes from its newest checkpoint as before)."""
        if run["rl"].get("keep_full_state") != "none":
            return None
        ckpts = run["run_dir"] / "checkpoints"
        steps = []
        for p in (ckpts.glob("global_step_*") if ckpts.is_dir() else []):
            try:
                steps.append(int(p.name.split("global_step_")[-1]))
            except ValueError:
                continue
        if not steps:
            return None
        return (f"D10 keep_full_state none: no resubmission, {ckpts} holds global_step_{max(steps)} and the run keeps "
                f"no training state (a new trainer would start again from step 0); the user decides")

    def check_keep_full_state(self, run: Dict[str, Any]) -> None:
        """q38 D10 (plan rl "keep_full_state", off unless set): the value and the plans it cannot go with."""
        keep = run["rl"].get("keep_full_state")
        if keep is None:
            return
        if keep not in ("latest", "none"):
            raise ChainError(f"rl keep_full_state must be latest, none or absent, not {keep!r}")
        if self.qa_env(run):
            raise ChainError("rl keep_full_state is a switch of the q38 stack (training_prep rl-config), not of the "
                             "QA env's rl-config")
        if keep == "none" and (run["rl"].get("extend") or self.plan.get("extend_to")):
            raise ChainError("rl keep_full_state none keeps no optimizer state: no extension (rl extend, plan "
                             "extend_to) can continue the run")
        if keep == "none" and not self.plan.get("rl_runs"):
            raise ChainError("rl keep_full_state none is for plan rl_runs (the matrix's runs)")

    def vision_crash_stop(self, name: str, run: Dict[str, Any], st: Dict[str, Any]) -> Optional[str]:
        """Plan rl guards "vision_token_crashes" (N; off unless given), the user's rule 91 (decision 99 of 2026-11-01:
        in the chain): a trainer that ended before the endpoint is recorded once (state["trainer_crashes"][name]: its
        job, its newest log and that log's image-token crash line, or None when the log is not new); the reason to
        stop the run when the last N attempts all ended with the crash, else None."""
        n = int((run["rl"].get("guards") or {}).get("vision_token_crashes") or 0)
        if not n:
            return None
        rec = self.state.setdefault("trainer_crashes", {}).setdefault(name, [])
        job = st.get("job_id")
        if not any(r.get("job_id") == job for r in rec):
            logs = sorted((run["run_dir"] / "logs").glob("rl-*.log"))
            new = logs and logs[-1].name not in {r.get("log") for r in rec}
            rec.append({"utc": now(), "job_id": job, "state": st.get("state"), "log": logs[-1].name if new else None,
                        "crash": vision_token_crash(read_tail(logs[-1])) if new else None})
            self.save()
        last = rec[-n:]
        if len(last) == n and all(r.get("crash") for r in last):
            return (f"rule 91: {n} trainer attempts in a row ended with the Qwen3-VL image-token crash "
                    f"(last: {last[-1]['crash'][:120]})")
        return None

    def trainer_note(self, run_dir: Path) -> Optional[str]:
        """q38, question 1: trainer_end_note of a run's newest trainer log (None without one)."""
        logs = sorted((run_dir / "logs").glob("rl-*.log")) if (run_dir / "logs").is_dir() else []
        return trainer_end_note(read_tail(logs[-1])) if logs else None

    def stall_watch(self, active: Dict[str, Dict[str, Any]], states: Dict[str, Any]) -> None:
        """q38, question 4 (warnings only; the user's OK of 2026-11-17 of DESIGN_ASYNC section 7): one poll over the
        running trainers.  The clock starts when the chain first sees a run's newest update number
        (state["update_seen"]); a running trainer whose number has not moved for stall_warning's line gets a warning in
        state["stall_warnings"][name] (with the q38 sampler's waiting warnings of its log), again every
        "repeat_minutes" while it lasts.  Plan rl "stall_warn": false turns it off, a dict overrides
        STALL_WARN_DEFAULTS.  Nothing is stopped or resubmitted."""
        seen = self.state.setdefault("update_seen", {})
        changed = False
        for name, run in active.items():
            opt = run["rl"].get("stall_warn", True)
            if opt is False or states.get(f"{name}/rl") != "RUNNING":
                continue
            settings = {**STALL_WARN_DEFAULTS, **(opt if isinstance(opt, dict) else {})}
            logs = job_logs(run["run_dir"], "rl", None)
            if not logs:
                continue
            text = "\n".join(p.read_text(errors="ignore") for p in logs)
            progress = rl_progress(text)
            t = self.clock()
            rec = seen.get(name) or {}
            if rec.get("update") != progress["last_update"]:
                seen[name] = {"update": progress["last_update"], "t": t}
                changed = True
                continue
            warning = stall_warning(progress["last_update"], t - float(rec["t"]),
                                    progress["seconds_per_update_mean_last10"], settings)
            if warning is None:
                continue
            past = self.state.setdefault("stall_warnings", {}).setdefault(name, [])
            if past and past[-1].get("update") == progress["last_update"] and \
                    t - float(past[-1].get("t", 0)) < float(settings["repeat_minutes"]) * 60:
                continue
            count, last = sampler_stuck(text)
            past.append({"utc": now(), "t": t, "update": progress["last_update"], "warning": warning,
                         "sampler_warnings": count, "last_sampler_warning": last})
            del past[:-20]  # the newest 20
            changed = True
        if changed:
            self.save()

    def qa_jobs(self, models: Dict[str, Tuple[str, Optional[str], Sequence[str]]]) -> Dict[str, Tuple[Any, ...]]:
        """Plan "qa_eval" (decision 2 甲 of 2026-11-01; off unless given): {"out": folder, "easi": a list of EASI
        benchmark keys or "easi_8" (SITE as its image and video parts, qa_eval.EASI_8_JOBS), "models": result names
        among the evaluate step's models (default: the plan's eval "models"), "limit": questions a benchmark (a
        smoke test; give it its own folder), "p0": a P0 question selection (the in-domain QA, the user's matrix v3
        follow-up of 2026-11-03; optional, "p0_res" its resolution, default 256)} -- the evaluate step's jobs
        {"qa_<benchmark>__<name>": (out/<benchmark>, name, model, None, options, "qa")}, one single-card job a model
        and benchmark (data_gen.interiorgs_v10.qa_eval easi, or p0 for "p0", with the plan's model type);
        out/<benchmark>/<name>/done.json marks one as done.  q38 (base zero-shot, 2026-11-20): "probe" (a probe file,
        the matrix's P1 probe of 838 questions; optional, off unless given) adds one job a model, qa_eval probe
        (vagen.q38.qa_probe), results out/probe/<name>; "probe_models" names its models (default: "models").
        q38 (2026-11-20; off unless given): "cards" {EASI benchmark: cards (job_sco.SPECS)} gives that benchmark's
        jobs more than one card -- the job gets them and qa_eval easi --cards N shows all N to lmms-eval, whose
        qwen3_vl class (one process, device_map "auto") spreads the model over them; the inputs and the decoding are
        unchanged (the 27B model's SITE video, 32 frames of up to 2560x1920 as 153,600 visual tokens, OOMed on one
        card).  A benchmark with more cards has a seventh element, its cards: (..., options, "qa", cards); every other
        job is as before.  q38 (2026-11-20; off unless given; EXPLORATORY, the user's OK for the 27B base model):
        "probe_variants" {VARIANT: {"max_tokens": N}} (probe_variants) adds, beside the main probe, one job a probe
        model "qa_<VARIANT>__<name>" -- the main probe's arguments and --max-tokens N (qa_eval probe, qa_probe run),
        one card, results out/<VARIANT>/<name>, so a variant never writes to or mixes into out/probe.  q38
        (2026-11-22, user OK; off unless given): "no_stack_dump" [EASI benchmark, ...] (qa_no_stack_dump) appends
        --no-stack-dump to those benchmarks' jobs' arguments (qa_eval easi without the stack-dump thread: C0 e5's
        mmsi_bench and 3dsrbench children died of SIGSEGV during the 15-min dump); every other job is as before."""
        qa = self.plan.get("qa_eval")
        if not qa:
            return {}
        from .qa_eval import EASI_8, EASI_8_JOBS

        benchmarks = list(EASI_8_JOBS) if qa.get("easi") == "easi_8" else list(qa.get("easi") or [])
        unknown = [b for b in benchmarks if b not in EASI_8 + EASI_8_JOBS]
        names = list(qa.get("models") or (self.plan.get("eval") or {}).get("models") or {})
        easi_names = list(qa.get("easi_models") or names)  # 2026-11-03: the QA RL pilot names each kind's models
        p0_names = list(qa.get("p0_models") or names)
        probe_names = list(qa.get("probe_models") or names) if qa.get("probe") else []  # q38
        stopped = set(self.state.get("guard_stops") or {})

        def reached(n: str) -> bool:  # a checkpoint a guard-stopped run never reached is not evaluated (evaluate)
            run, _, step = n.rpartition("_")
            return not (run in stopped and step.isdigit())

        wanted = [n for n in dict.fromkeys(easi_names + p0_names + probe_names) if n in models or reached(n)]
        missing = [n for n in wanted if n not in models]
        if unknown or missing:
            raise ChainError(f"qa_eval: benchmarks not in EASI-8 {unknown}; models the evaluate step lacks {missing}")
        cards = self.qa_cards(benchmarks)  # q38: {benchmark: cards > 1}; empty without plan qa_eval "cards"
        no_dump = self.qa_no_stack_dump(benchmarks)  # q38: empty without plan qa_eval "no_stack_dump"
        variants = self.probe_variants()  # q38: {variant: {"max_tokens": N}}; empty without qa_eval "probe_variants"
        kind = str(self.plan.get("model_type") or "qwen2_5_vl")
        out = Path(qa["out"])
        limit = ["--limit", str(qa["limit"])] if qa.get("limit") else []
        jobs = {f"qa_{b}__{n}": (out / b, n, models[n][0], None,
                                 ["easi", "--benchmark", b, "--model-type", kind, *limit], "qa")
                for b in benchmarks for n in easi_names if n in models}
        for name, job in jobs.items():  # q38: the benchmarks given more cards (none without plan qa_eval "cards")
            b = job[0].name
            if b in cards:
                jobs[name] = (*job[:4], [*job[4], "--cards", str(cards[b])], "qa", cards[b])
        for name, job in jobs.items():  # q38: the benchmarks without the stack-dump thread (none without the key)
            if job[0].name in no_dump:
                jobs[name] = (*job[:4], [*job[4], "--no-stack-dump"], *job[5:])
        if qa.get("p0"):
            jobs.update({f"qa_p0__{n}": (out / "p0", n, models[n][0], None,
                                         ["p0", "--selection", str(qa["p0"]), "--res", str(qa.get("p0_res", 256)),
                                          "--model-type", kind, *limit], "qa") for n in p0_names if n in models})
        if qa.get("probe"):  # q38 (2026-11-20): the P1 probe, one single-card job a model
            jobs.update({f"qa_probe__{n}": (out / "probe", n, models[n][0], None,
                                            ["probe", "--probe", str(qa["probe"]), "--model-type", kind, *limit], "qa")
                         for n in probe_names if n in models})
        for v, spec in variants.items():  # q38: the exploratory probe variants, each in its own folder out/<variant>
            jobs.update({f"qa_{v}__{n}": (out / v, n, models[n][0], None,
                                          ["probe", "--probe", str(qa["probe"]), "--model-type", kind, *limit,
                                           "--max-tokens", str(spec["max_tokens"])], "qa")
                         for n in probe_names if n in models})
        return jobs

    PROBE_VARIANT_MAX_TOKENS = 3072  # q38: a variant's budget at most (the probe's vLLM max_model_len is 4096)

    def probe_variants(self) -> Dict[str, Dict[str, int]]:
        """q38 (2026-11-20): plan "qa_eval" "probe_variants" {VARIANT: {"max_tokens": N}}, exploratory variants of the
        P1 probe (needs qa_eval "probe").  VARIANT an identifier starting with "probe" other than "probe" (its jobs'
        folder and name; never the main probe's, an EASI benchmark's or p0's); the value only "max_tokens", an int in
        1..PROBE_VARIANT_MAX_TOKENS.  Empty without the key (the QA jobs as before)."""
        qa = self.plan.get("qa_eval") or {}
        given = qa.get("probe_variants")
        if given is None or given == {}:
            return {}
        if not isinstance(given, dict):
            raise ChainError(f"qa_eval probe_variants must be {{variant: {{\"max_tokens\": N}}}}, not {given!r}")
        if not qa.get("probe"):
            raise ChainError("qa_eval probe_variants needs qa_eval probe (the probe file)")
        top = self.PROBE_VARIANT_MAX_TOKENS
        bad = {k: v for k, v in given.items()
               if not (isinstance(k, str) and k.isidentifier() and k.startswith("probe") and k != "probe")
               or not (isinstance(v, dict) and set(v) == {"max_tokens"} and isinstance(v["max_tokens"], int)
                       and not isinstance(v["max_tokens"], bool) and 1 <= v["max_tokens"] <= top)}
        if bad:
            raise ChainError(f"qa_eval probe_variants: {bad} -- each key an identifier starting with \"probe\" (not "
                             f"\"probe\" itself), each value {{\"max_tokens\": an int in 1..{top}}}")
        return {k: {"max_tokens": int(v["max_tokens"])} for k, v in given.items()}

    def qa_cards(self, benchmarks: Sequence[str]) -> Dict[str, int]:
        """q38 (2026-11-20): plan "qa_eval" "cards" {EASI benchmark: cards}, the benchmarks given more than one card
        (a QA job's default); each must be one of qa_jobs' EASI benchmarks and its cards one of job_sco.SPECS.  Empty
        without the key (every QA job one card, as before)."""
        from . import job_sco

        given = (self.plan.get("qa_eval") or {}).get("cards") or {}
        if not isinstance(given, dict):
            raise ChainError(f"qa_eval cards must be {{benchmark: cards}}, not {given!r}")
        bad = {b: c for b, c in given.items()
               if b not in benchmarks or isinstance(c, bool) or not isinstance(c, int) or c not in job_sco.SPECS}
        if bad:
            raise ChainError(f"qa_eval cards: {bad} -- each key one of this plan's EASI benchmarks {list(benchmarks)}, "
                             f"each value one of {sorted(job_sco.SPECS)}")
        return {b: c for b, c in given.items() if c > 1}

    def qa_no_stack_dump(self, benchmarks: Sequence[str]) -> List[str]:
        """q38 (2026-11-22, user OK): plan "qa_eval" "no_stack_dump" [EASI benchmark, ...], the benchmarks whose jobs
        run qa_eval easi --no-stack-dump (no faulthandler stack-dump thread); each must be one of qa_jobs' EASI
        benchmarks.  Empty without the key (every QA job as before)."""
        given = (self.plan.get("qa_eval") or {}).get("no_stack_dump")
        if given is None or given == []:
            return []
        if not isinstance(given, list) or not all(isinstance(b, str) for b in given):
            raise ChainError(f"qa_eval no_stack_dump must be a list of EASI benchmarks, not {given!r}")
        bad = [b for b in given if b not in benchmarks]
        if bad:
            raise ChainError(f"qa_eval no_stack_dump: {bad} -- each one of this plan's EASI benchmarks "
                             f"{list(benchmarks)}")
        return list(dict.fromkeys(given))

    def external_renderer_state(self, name: str, run_dir: Path, info: Dict[str, Any]) -> Dict[str, Any]:
        """Round 12 freeze (the user's decision of 2026-10-24): a render service outside sco (renderer_external.json),
        as a job state: EXTERNAL while it answers /health (and for fewer than EXTERNAL_DOWN_CHECKS failed polls in a
        row), then EXTERNAL_DOWN (finished): the file is set aside and recorded, so the run gets an sco service again."""
        fails = self.__dict__.setdefault("_external_fails", {})
        if renderer_healthy(str(info["endpoint"])):
            fails[name] = 0
            return {"state": "EXTERNAL", "finished": False}
        fails[name] = fails.get(name, 0) + 1
        if fails[name] < EXTERNAL_DOWN_CHECKS:
            return {"state": "EXTERNAL", "finished": False, "unanswered": fails[name]}
        fails[name] = 0
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        (run_dir / EXTERNAL_RENDERER).replace(run_dir / f"renderer_external.down-{stamp}.json")
        self.state.setdefault("external_renderers", {}).setdefault(name, []).append(
            {"utc": now(), "endpoint": info["endpoint"], "event": f"no answer in {EXTERNAL_DOWN_CHECKS} polls"})
        self.save()
        return {"state": "EXTERNAL_DOWN", "finished": True}

    def note_hosts(self, what: str, st: Dict[str, Any]) -> Optional[List[str]]:
        """Round 12 batch (plan "record_nodes"): the machines (host IPs) a job runs or ran on, looked up once it has
        left the queue and kept in state["job_hosts"] (a deleted job can no longer be looked up); None without the
        switch, for a job still waiting or when sco does not give them (looked up again at the next poll)."""
        from . import job_sco

        job_id = st.get("job_id")
        if not self.plan.get("record_nodes") or not job_id or st.get("state") in job_sco.WAITING | {"NOT_FOUND", None}:
            return None
        known = self.state.setdefault("job_hosts", {})
        if job_id not in known:
            hosts = job_machines(str(job_id))
            if not hosts:
                return None
            known[job_id] = {"what": what, "hosts": hosts, "state": st.get("state"), "utc": now()}
            self.save()
        return known[job_id]["hosts"]

    def note_queue(self, what: str, run: Path, job_dir: str, st: Dict[str, Any]) -> None:
        """Round 12 batch: how long a job waited for cards (its creation to its start; still waiting: to now)."""
        job_id = st.get("job_id")
        if not job_id or not st.get("create_time"):
            return
        try:
            created = datetime.datetime.fromisoformat(str(st["create_time"]).replace("Z", "+00:00"))
            end = (datetime.datetime.fromisoformat(str(st["start_time"]).replace("Z", "+00:00")) if st.get("start_time")
                   else datetime.datetime.now(datetime.timezone.utc))
        except ValueError:
            return
        prepared = run / job_dir / "prepared.json"
        pool = json.loads(prepared.read_text()).get("pool") if prepared.is_file() else None
        self.state.setdefault("queue", {})[job_id] = {
            "what": what, "pool": pool, "created": str(st["create_time"]), "started": st.get("start_time"),
            "queued_s": round((end - created).total_seconds())}

    # -------------------------------------------------------------- bookkeeping
    def save(self) -> None:
        self.state["updated_utc"] = now()
        groups = self.sft_groups()
        if list(groups) == [""]:
            self.state["sft"] = sft_progress(self.lf_dir("") / "model")
        else:
            self.state["sft_groups"] = {g: sft_progress(self.lf_dir(g) / "model") for g in groups}
        if self.plan.get("rl_runs"):
            runs_state = {}
            for name, run in self.rl_runs().items():
                logs = sorted((run["run_dir"] / "logs").glob("rl-*.log")) if (run["run_dir"] / "logs").is_dir() else []
                if logs:
                    text = "\n".join(p.read_text(errors="ignore") for p in logs)
                    runs_state[name] = rl_progress(text)
                    blocks = block_stats(run["run_dir"] / "rollout_data", text)
                    runs_state[name]["blocks"] = {k: {x: y for x, y in v.items() if x != "families"}
                                                  for k, v in blocks.items()}
                    runs_state[name]["family_success"] = {k: v["families"] for k, v in blocks.items()}
            if runs_state:
                self.state["rl_runs"] = runs_state
        else:
            logs = sorted((self.tr / "rl_run" / "logs").glob("rl-*.log")) if (self.tr / "rl_run" / "logs").is_dir() else []
            if logs:
                self.state["rl"] = rl_progress("\n".join(p.read_text(errors="ignore") for p in logs))
                self.state["rl"]["val_keep_training"] = keep_training(self.state["rl"]["val_success"])
        self.tr.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=1, ensure_ascii=False))
        tmp.replace(self.state_path)
        (self.tr / "PROGRESS.md").write_text(render_markdown(self.state), encoding="utf-8")

    def mark(self, step: str, **fields: Any) -> None:
        self.state["steps"][step].update(fields)
        self.save()

    def sh(self, args: List[str], cwd: Optional[Path] = None, log: Optional[Path] = None) -> None:
        env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1")
        res = subprocess.run(args, cwd=str(cwd or ROOT), env=env, capture_output=True, text=True)
        if log is not None:
            log.parent.mkdir(parents=True, exist_ok=True)
            log.write_text(f"$ {' '.join(args)}\n{res.stdout}\n{res.stderr}")
        if res.returncode != 0:
            raise ChainError(f"{' '.join(args[:4])} ... exited {res.returncode}: {res.stderr.strip()[-600:]}")

    # -------------------------------------------------------------- sco jobs
    def wait_jobs(self, step: str, jobs: Dict[str, Callable[[], Dict[str, Any]]], main: str,
                  on_finish: Optional[Callable[[], None]] = None) -> None:
        """Poll until ``main`` finishes; any job failing first stops the step."""
        while True:
            states = {name: fn() for name, fn in jobs.items()}
            self.mark(step, jobs={n: s.get("state") for n, s in states.items()})
            if states[main].get("finished"):
                if on_finish is not None:
                    on_finish()
                if states[main].get("state") != "SUCCEEDED":
                    raise ChainError(f"job {main} ended {states[main].get('state')}")
                return
            for name, s in states.items():
                if name != main and s.get("finished") and s.get("state") != "SUCCEEDED":
                    raise ChainError(f"job {name} ended {s.get('state')} while {main} was running")
                if s.get("state") == "NOT_FOUND" or self.suspended_over(s):  # deleted, or stopped by someone / the pool
                    raise ChainError(f"job {name} is {s.get('state')}")
            self.sleep(POLL_S)

    def wait_all(self, step: str, runs: Dict[str, Path], on_retry: Optional[Callable[[str], None]] = None) -> None:
        """Poll until every job of ``runs`` ({name: run folder}) finished; every job is deleted afterwards; a job
        that did not succeed fails the step (after the others ended too), unless plan "retries" allows resubmitting
        it (``on_retry(name)`` runs first)."""
        from . import job_sco

        pending, ended = dict(runs), {}
        try:
            while pending:
                for name, run in list(pending.items()):
                    st = job_sco.status(run)
                    self.note_queue(f"{step}/{name}", run, "job", st)
                    done = self.job_gone(st)
                    if done and st.get("state") != "SUCCEEDED" and self.take_retry(
                            f"{step}/{name}", step, st.get("job_id"), f"ended {st.get('state')}"):
                        job_sco.delete(run)
                        if on_retry is not None:
                            on_retry(name)
                        job_sco.submit(run)
                        continue
                    if done:
                        ended[name] = st.get("state")
                        job_sco.delete(run)
                        pending.pop(name)
                self.mark(step, jobs={**{n: "RUNNING" for n in pending}, **ended})
                if pending:
                    self.sleep(POLL_S)
        finally:  # a failed poll leaves no job behind
            for run in runs.values():
                if (run / "job" / "submission.json").exists():
                    job_sco.delete(run)
        bad = {n: s for n, s in ended.items() if s != "SUCCEEDED"}
        if bad:
            raise ChainError("jobs did not succeed: " + ", ".join(f"{n} ({s})" for n, s in sorted(bad.items())))

    # -------------------------------------------------------------- steps
    def job_env(self) -> Dict[str, str]:
        """The model line (2026-10-24): what the plan's "model_type" (vagen/models/model_types.py; default
        Qwen2.5-VL) gives every job through job_sco.PASS_ENV -- the type, its Python and environment -- and with plan rl
        "logprob_audit" the folder of the trainer's per-update rollout-vs-trainer log-probability files; plan
        "job_prefix" names the jobs (job_sco.submit).  Empty without them: every job as before."""
        from vagen.models.model_types import DEFAULT, get

        env: Dict[str, str] = {}
        if self.plan.get("job_prefix"):
            env["VAGEN_LITE_JOB_PREFIX"] = str(self.plan["job_prefix"])
        name = self.plan.get("model_type")
        if name and name != DEFAULT:
            kind = get(name)
            env["VAGEN_LITE_MODEL_TYPE"] = kind.name
            if kind.python:
                env["VAGEN_LITE_PYTHON"] = kind.python
            env.update(dict(kind.env))
        if (self.plan.get("rl") or {}).get("logprob_audit"):
            env["VAGEN_D0_3_SMOKE_DIR"] = str(self.tr / "logprob_audit")
        if self.plan.get("gpu_log"):  # the model line (2026-10-25): each card's memory in RUN/logs/gpu_mem_<mode>.csv
            env["VAGEN_LITE_GPU_LOG"] = "1"
        if self.plan.get("trainer_attn"):  # the model line (2026-10-26): the trainer's attention (verl fsdp_workers
            # reads TRANSFORMERS_ATTN_IMPLEMENTATION), over the type's own; e.g. "sdpa" for the Qwen3-VL control
            env["TRANSFORMERS_ATTN_IMPLEMENTATION"] = str(self.plan["trainer_attn"])
        if self.eval_cards() != DEFAULT_EVAL_CARDS:  # q38: the job script gives an eval / qa job that many cards
            env["VAGEN_LITE_EVAL_CARDS"] = str(self.eval_cards())
        return env

    def eval_cards(self) -> int:
        """q38 (question 6 of DESIGN_ASYNC, the user's OK of 2026-11-17): plan "eval_cards" (default 1), the cards of
        every action evaluation job -- eval_jobs (not its QA jobs: one card) and watch_checkpoints (eval
        "stop_invalid"); 2 for Qwen3.8-27B (card 0 the render service, card 1 vLLM).  One of job_sco.SPECS."""
        from . import job_sco

        cards = int(self.plan.get("eval_cards", DEFAULT_EVAL_CARDS))
        if cards not in job_sco.SPECS:
            raise ChainError(f"plan eval_cards must be one of {sorted(job_sco.SPECS)}, not {cards}")
        return cards

    def check_code(self) -> None:
        if self.plan.get("model_type") and self.plan.get("model"):  # the model line: the plan's type is the model's
            from vagen.models.model_types import check

            try:
                check(self.plan["model_type"], str(self.plan["model"]))
            except ValueError as exc:
                raise ChainError(str(exc))
        want = self.plan["commit"]
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        if not head.startswith(want) and not want.startswith(head):
            raise ChainError(f"checkout is {head}, the plan names {want}")
        status = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                                capture_output=True, text=True).stdout.splitlines()
        changed, ignored = code_changes(status)
        if changed:
            raise ChainError(f"tracked files differ from {head[:8]}: {changed[:5]}")
        if ignored:  # round 12: other sessions' uncommitted documents (training never reads docs/)
            self.mark("check_code", note=f"uncommitted documents left as they are: {ignored[:5]}")
        from .job_sco import WORKTREE

        if Path(WORKTREE).resolve() != ROOT.resolve():
            raise ChainError(f"job_sco.WORKTREE {WORKTREE} is not this checkout {ROOT}")

    def render(self) -> None:
        from . import pilot_sco
        from .pilot import safe_name

        if self.lf_given():  # matrix v2: the SFT data comes ready-made; its images are checked by the builder
            self.mark("render", note="SFT data built elsewhere (sft_lf_dirs); nothing to render")
            return
        frames = [json.loads(l) for l in (self.sft_dir / "frames.jsonl").read_text().splitlines() if l.strip()]
        plain = self.sft_dir / "frames" / "plain"

        def missing() -> int:
            return sum(1 for f in frames if not (plain / safe_name(f["frame_id"])).is_file())

        if missing() == 0:
            return
        if not (self.sft_dir / "job" / "submission.json").exists():
            pilot_sco.prepare(self.sft_dir, self.plan["gs_root"])
            pilot_sco.submit(self.sft_dir)
        job_id = json.loads((self.sft_dir / "job" / "submission.json").read_text())["job_id"]
        self.mark("render", job_ids={"render": job_id})

        def st() -> Dict[str, Any]:
            d = pilot_sco.describe(job_id)
            return {"state": d.get("state"), "finished": d.get("state") in pilot_sco.FINISHED}

        try:
            self.wait_jobs("render", {"render": st}, "render")
        finally:
            pilot_sco.delete(self.sft_dir)
        n = missing()
        if n:
            raise ChainError(f"{n} of {len(frames)} SFT frames missing after the render job")

    def sft_data(self) -> None:
        py = sys.executable
        given = self.plan.get("sft_lf_dirs") or {}
        checked = {g: self.check_lf_dir(g) for g in self.sft_groups() if g in given}  # matrix v2: ready-made folders
        if checked:
            self.mark("sft_data", lf_dirs=checked)
        if self.lf_given():  # sft-records would rewrite sft_dir's conversations, which these folders do not use
            self.mark("sft_data", note="SFT data built elsewhere (sft_lf_dirs)")
            return
        if self.plan.get("sft_records", True):  # round 12 batch: false = the conversation files exist already
            records = [py, "-m", "data_gen.interiorgs_v10.training_prep", "sft-records", "--dir", str(self.sft_dir)]
            if self.plan.get("scenes_root"):  # round 10: inserted blocked turns need the scenes' collision detectors
                records += ["--scenes-root", str(self.plan["scenes_root"])]
            self.sh(records, log=self.tr / "logs" / "sft_records.log")
        for group, trajectory in self.sft_groups().items():
            if group in given:
                continue
            if not (self.sft_dir / trajectory).is_file():
                raise ChainError(f"sft-records wrote no {trajectory} for group {group or 'default'}")
            lf = self.lf_dir(group)
            args = [py, "prepare_active_spatial_sft.py", "--trajectory", str(self.sft_dir / trajectory),
                    "--split-manifest", str(self.sft_dir / "split_manifest.json"),
                    "--task-registry", str(self.sft_dir / "task_registry.jsonl"), "--qa-probability", "0",
                    "--allow-unreviewed-trajectories", "--save-per-epoch", "--model", self.plan["model"],
                    "--epochs", str(int(self.plan.get("sft_epochs", 3))), "--out", str(lf)]
            if self.plan.get("keep_text"):
                args.append("--keep-text")
            if self.plan.get("sft_learning_rate"):  # round 12 freeze: the short format SFT (default 1e-5)
                args += ["--learning-rate", str(float(self.plan["sft_learning_rate"]))]
            if self.plan.get("model_type"):  # the model line: the type's LLaMA-Factory template
                args += ["--model-type", str(self.plan["model_type"])]
            if self.plan.get("sft_logging_steps"):  # the model line: a smoke SFT logs every step
                args += ["--logging-steps", str(int(self.plan["sft_logging_steps"]))]
            self.sh(args, cwd=ROOT / "scripts", log=self.tr / "logs" / f"prepare_sft{'_' + group if group else ''}.log")
            if not (lf / "train.yaml").is_file():
                raise ChainError(f"prepare_active_spatial_sft.py wrote no train.yaml in {lf}")

    def sft(self) -> None:
        from . import job_sco

        runs = {}
        for group in self.sft_groups():
            run = self.tr / (f"sft_{group}" if group else "sft")
            run.mkdir(parents=True, exist_ok=True)
            if not (run / "job" / "submission.json").exists():
                job_sco.prepare(run, 8, ["sft", str(self.lf_dir(group))], pool=self.job_pool())
                job_sco.submit(run)
            runs[group or "sft"] = run
        self.mark("sft", job_ids={n: json.loads((r / "job" / "submission.json").read_text())["job_id"]
                                  for n, r in runs.items()})

        def fresh_model_folder(name: str) -> None:  # a resubmitted SFT starts over (save_only_model: no resume)
            model = self.lf_dir("" if name == "sft" else name) / "model"
            if model.exists():
                k = 1
                while (model.parent / f"model_failed_{k}").exists():
                    k += 1
                model.rename(model.parent / f"model_failed_{k}")

        self.wait_all("sft", runs, on_retry=fresh_model_folder)
        for group in self.sft_groups():
            model = self.lf_dir(group) / "model"
            if not (model / "config.json").is_file() or not list(model.glob("*.safetensors")):
                raise ChainError(f"no final SFT model in {model}")

    def eval_jobs(self, step: str, jobs: Dict[str, Tuple[Path, str, str, Optional[str], Sequence[str]]]) -> None:
        """Single-card evaluation jobs {run name: (eval set folder, result name, model, prompt format, options)},
        at most max_eval_jobs at a time; a result folder with done.json is not evaluated again; every job is
        deleted when it ends; incomplete results fail the step.  A sixth element names another job script mode
        (qa_jobs: "qa", whose arguments are the folder, the result name, the model and the options); a seventh, the
        cards of such a job (q38: plan qa_eval "cards"; without it one card)."""
        from . import job_sco

        jobs = {n: j for n, j in jobs.items() if not (j[0] / j[1] / "done.json").exists()}
        missing = [f"{n}: {j[2]}" for n, j in jobs.items() if not (Path(j[2]) / "config.json").is_file()]
        if missing:  # checked before any job is submitted
            raise ChainError("no model to evaluate for " + "; ".join(missing))
        limit = int(self.plan.get("max_eval_jobs", DEFAULT_MAX_EVAL_JOBS))
        queue = list(jobs.items())
        running: Dict[str, Path] = {}
        states: Dict[str, str] = {}  # each running job's latest state (one still waiting for its card is not running)
        ended: Dict[str, str] = {}
        failed: List[str] = []
        try:
            while queue or running:
                while queue and len(running) < limit:
                    name, (eval_dir, result, model, prompt_format, options, *mode) = queue.pop(0)
                    run = self.tr / "eval_runs" / name
                    run.mkdir(parents=True, exist_ok=True)
                    if not (run / "job" / "submission.json").exists():
                        args = ([mode[0], str(eval_dir), result, str(model), *options] if mode else
                                ["eval", str(eval_dir), result, str(model), prompt_format or "-", *options])
                        # q38: 2 for the 27B model; a QA job keeps one (qa_eval uses the first visible card only)
                        # unless qa_jobs gave it more (plan qa_eval "cards": a seventh element)
                        cards = (int(mode[1]) if len(mode) > 1 else 1) if mode else self.eval_cards()
                        job_sco.prepare(run, cards, args, pool=self.job_pool(cards=cards))
                        job_sco.submit(run)
                    running[name] = run
                for name, run in list(running.items()):
                    st = job_sco.status(run)
                    states[name] = str(st.get("state") or "RUNNING")
                    self.note_queue(f"{step}/{name}", run, "job", st)
                    if self.job_gone(st):
                        eval_dir, result = jobs[name][0], jobs[name][1]
                        if not (eval_dir / result / "done.json").exists() and self.take_retry(
                                f"{step}/{name}", "evaluation", st.get("job_id"), f"ended {st.get('state')} without results"):
                            job_sco.delete(run)
                            drop_partial_line(eval_dir / result / "results.jsonl")
                            job_sco.submit(run)  # the evaluation goes on from the results already written
                            continue
                        if not (eval_dir / result / "done.json").exists():
                            failed.append(f"{name} ({st.get('state')})")
                        ended[name] = st.get("state")
                        job_sco.delete(run)
                        running.pop(name)
                self.mark(step, jobs={**{n: states.get(n, "RUNNING") for n in running}, **ended, "queued": len(queue)})
                if queue or running:
                    self.sleep(POLL_S)
        finally:  # a failed submission or poll leaves no job behind
            for run in running.values():
                if (run / "job" / "submission.json").exists():
                    job_sco.delete(run)
        if failed:
            raise ChainError("evaluation jobs without complete results: " + ", ".join(failed))

    def tables(self) -> None:
        for eval_dir in self.eval_sets().values():
            self.sh([sys.executable, "-m", "data_gen.interiorgs_v10.evaluation", "table", "--eval", str(eval_dir)],
                    log=self.tr / "logs" / f"eval_table_{eval_dir.name}.log")

    def sft_epochs(self, group: str) -> List[Tuple[int, Path]]:
        """The epoch checkpoints of a group that are evaluated and picked from (round 12 batch: plan
        "sft_eval_epochs" limits them)."""
        ckpts = epoch_checkpoints(self.lf_dir(group) / "model")
        wanted = self.plan.get("sft_eval_epochs")
        return [(e, p) for e, p in ckpts if not wanted or e in {int(x) for x in wanted}]

    def run_eval_options(self, options: Sequence[str], run: Dict[str, Any]) -> List[str]:
        """The evaluation options for a run's checkpoints: its format example and lenient reading (round 12 freeze)."""
        report = run["rl_dir"] / "rl_config_report.json"
        rep = json.loads(report.read_text()) if report.is_file() else {}
        return eval_options_for(options, rep.get("format_example"), bool(rep.get("lenient_parse")))

    def sft_format_example(self) -> Optional[str]:
        """The format example the chain's SFT conversations show (training_prep.sft_format_examples), None when they
        show neither or there are none."""
        from .training_prep import sft_format_examples

        paths = [self.sft_dir / t for t in self.sft_groups().values() if (self.sft_dir / t).is_file()]
        found = sft_format_examples(paths) if paths else []
        if len(found) > 1:
            raise ChainError(f"the SFT groups show different format examples: {found}")
        return found[0] if found else None

    def sft_eval(self) -> None:
        sets = self.eval_sets()
        if not sets or not self.plan.get("sft_groups"):
            self.mark("sft_eval", note="not planned")
            return
        if self.plan.get("sft_eval_sets"):  # round 12 batch: e.g. the validation set only
            sets = {k: v for k, v in sets.items() if k in set(self.plan["sft_eval_sets"])}
        options = eval_options_for((self.plan.get("eval") or {}).get("options") or [], self.sft_format_example())
        jobs = {}
        for group in self.sft_groups():
            ckpts = self.sft_epochs(group)
            if not ckpts:
                raise ChainError(f"no epoch checkpoints in {self.lf_dir(group) / 'model'}")
            for epoch, path in ckpts:
                for set_name, eval_dir in sets.items():
                    result = f"sft_{group}_e{epoch}"
                    jobs[f"{set_name}__{result}"] = (eval_dir, result, str(path), None, options)
        self.mark("sft_eval", planned=sorted(jobs))
        self.eval_jobs("sft_eval", jobs)
        self.tables()

    def pick_sft(self) -> None:
        sets = self.eval_sets()
        if not sets or not self.plan.get("sft_groups"):
            self.mark("pick_sft", note="not planned")
            return
        select_by = self.plan.get("select_by") or next(iter(sets))
        if select_by not in sets:
            raise ChainError(f"select_by {select_by!r} is not one of the eval sets {sorted(sets)}")
        candidates: Dict[str, str] = {}  # result name -> checkpoint, in tie-break order (epoch, then group)
        for group in self.sft_groups():
            for epoch, path in self.sft_epochs(group):
                candidates[f"sft_{group}_e{epoch}"] = str(path)
        order = sorted(candidates, key=lambda n: (int(n.rsplit("_e", 1)[1]), list(self.sft_groups()).index(n[4:].rsplit("_e", 1)[0])))
        scores = {n: success_rate(sets[select_by] / n) for n in order}
        if any(v is None for v in scores.values()):
            raise ChainError("missing validation results for " + ", ".join(n for n, v in scores.items() if v is None))
        best = pick_best(scores, order)
        others = {s: {n: success_rate(d / n) for n in order} for s, d in sets.items()
                  if s != select_by and (not self.plan.get("sft_eval_sets") or s in self.plan["sft_eval_sets"])}
        self.mark("pick_sft", decision={"select_by": select_by, "scores": scores, "best": best,
                                        "model": candidates[best], "other_sets": others})

    def qa_env(self, run: Dict[str, Any]) -> bool:
        """The QA RL pilot (2026-11-03): a run on P0 questions (plan rl "env": "p0_qa"), without a render service."""
        env = run["rl"].get("env")
        if env not in (None, "p0_qa"):
            raise ChainError(f"rl env must be p0_qa or absent (the action env), not {env!r}")
        return env == "p0_qa"

    def rl_config(self) -> None:
        self.check_endpoint_complete_key()  # q38 D8 (gated): before any rl-config runs
        for run in self.rl_runs().values():  # q38 D10 (gated): every run's switch checked before any rl-config runs
            self.check_keep_full_state(run)
        for name, run in self.rl_runs().items():
            rl = run["rl"]
            if self.qa_env(run):  # the QA RL pilot: its own rl-config (data_gen.interiorgs_v10.qa_rl)
                if not self.plan.get("rl_runs"):
                    raise ChainError("rl env p0_qa needs plan rl_runs")
                if not rl.get("rows") or not rl.get("val_rows"):
                    raise ChainError("rl env p0_qa needs rl rows and val_rows (qa_rl rows files)")
                args = [sys.executable, "-m", "data_gen.interiorgs_v10.qa_rl", "rl-config", "--rows", str(rl["rows"]),
                        "--val-rows", str(rl["val_rows"]), "--model", str(self.sft_model()),
                        "--name", self.plan.get("rl_name", "v10_qa_rl") + (f"_{name}" if name else ""),
                        "--run-root", str(run["run_dir"]), "--out", str(run["rl_dir"])]
                for key, flag in (("seed", "--seed"), ("candidates", "--candidates"),
                                  ("target_groups", "--target-groups"), ("response_length", "--response-length"),
                                  ("save_freq", "--save-freq")):
                    if rl.get(key) is not None:
                        args += [flag, str(rl[key])]
                self.sh(args, log=self.tr / "logs" / f"rl_config{'_' + name if name else ''}.log")
                continue
            args = [sys.executable, "-m", "data_gen.interiorgs_v10.training_prep", "rl-config",
                    "--rows", str(rl.get("rows") or self.sft_dir / "rows.jsonl"),
                    "--gs-root", self.plan["gs_root"], "--model", str(self.sft_model()),
                    "--name", self.plan.get("rl_name", "v10_rl_s0") + (f"_{name}" if name else ""),
                    "--run-root", str(run["run_dir"]),
                    "--val-limit", str(self.plan.get("val_limit", 64)), "--out", str(run["rl_dir"])]
            if self.plan.get("ppo_template"):  # round 12: optional with a standard configuration
                args += ["--ppo-template", str(self.plan["ppo_template"])]
            for key, flag in (("standard", "--standard"), ("seed", "--seed"), ("history_mode", "--history-mode"),
                              ("format_example", "--format-example"), ("invalid_penalty", "--invalid-penalty"),
                              ("group_filter", "--group-filter"), ("keep_std_threshold", "--keep-std-threshold"),
                              ("keep_std_floor", "--keep-std-floor"),
                              ("progress_version", "--progress-version"),
                              ("distance_tables", "--distance-tables"),  # round 13 (B): the optimal progress
                              ("progress_reward_scale", "--progress-reward-scale"),
                              ("progress_adv_weight", "--progress-adv-weight"),
                              ("kl_loss_coef", "--kl-loss-coef"), ("actor_lr", "--actor-lr"),
                              ("checkpoint_every", "--checkpoint-every"),
                              ("critic_warmup", "--critic-warmup"),
                              ("test_freq", "--test-freq"), ("val_tasks", "--val-tasks"),
                              ("train_batch_size", "--train-batch-size"),
                              ("ppo_mini_batch_size", "--ppo-mini-batch-size"), ("save_freq", "--save-freq"),
                              ("keep_full_state", "--keep-full-state")):  # q38 D10 (gated)
                if rl.get(key) is not None:
                    args += [flag, str(rl[key])]
            for key, flag in (("progress_weights", "--progress-weights"), ("milestone_rewards", "--milestone-rewards")):
                if rl.get(key) is not None:  # round 12 freeze, the dense-reward design variants: three numbers
                    value = rl[key]
                    args += [flag, ",".join(str(x) for x in value) if isinstance(value, (list, tuple)) else str(value)]
            for key, flag in (("greedy_val", "--greedy-val"), ("no_internal_val", "--no-internal-val"),
                              ("lenient_parse", "--lenient-parse"), ("invalid_turn_nonpositive", "--invalid-turn-nonpositive"),
                              ("logprob_audit", "--rollout-log-probs"),  # the model line: the log-probability audit
                              ("logprob_tokens", "--logprob-tokens")):  # and its per-token files (2026-10-26)
                if rl.get(key):
                    args.append(flag)
            if self.plan.get("model_type"):  # the model line: the type's PPO-config overrides (model_types.rl_overrides)
                args += ["--model-type", str(self.plan["model_type"])]
            if self.plan.get("rl_runs") and run["reward_preset"]:
                args += ["--reward-preset", run["reward_preset"]]
            if rl.get("task_pool"):  # round 11: RL trains on tasks SFT never trained on, checked against the SFT data
                args += ["--task-pool", str(rl["task_pool"]), "--sft-trajectories",
                         *[str(self.sft_dir / t) for t in self.sft_groups().values()]]
            if rl.get("exclude"):
                args += ["--exclude", str(rl["exclude"])]
            for key, flag in (("opt_package", "--opt-package"), ("candidates", "--candidates"),
                              ("target_groups", "--target-groups"), ("rollouts", "--rollouts"),
                              ("curriculum_easy_updates", "--curriculum-easy-updates"),
                              ("curriculum_max_dstar", "--curriculum-max-dstar"), ("entropy_coeff", "--entropy-coeff")):
                if rl.get(key) is not None:  # round 11: the optimisation package; round 12 batch: easy tasks first,
                    # the entropy bonus (0 is passed too)
                    args += [flag, str(rl[key])]
            self.sh(args, log=self.tr / "logs" / f"rl_config{'_' + name if name else ''}.log")

    def rl(self) -> None:
        if not self.plan.get("rl_runs"):
            self._ppo("rl", int(self.plan["endpoint"]))
            return
        while True:
            try:
                self._ppo_runs("rl", int(self.plan["endpoint"]))
                return
            except SignalCheckFailed as exc:
                fallback = self.plan.get("rl_fallback_model")
                if not fallback:  # round 12 batch: no fallback start model (RL from the original model)
                    raise ChainError(f"signal check missed, RL stopped (no fallback start model): {exc}") from None
                if self.state.get("rl_model_override"):
                    raise ChainError(f"signal check missed again, RL stopped: {exc}") from None
                attempt = int(self.state.get("rl_attempt", 1))
                self.archive_rl_runs(f"attempt{attempt}")
                self.state["rl_model_override"] = str(fallback)
                self.state["rl_attempt"] = attempt + 1
                self.mark("rl", note=f"signal check missed ({exc}); restarting from {fallback}")
                self.rl_config()

    def archive_rl_runs(self, tag: str) -> None:
        """Move every run's config and run folder to TR/rl_attempts/<tag>_<name>_{config,run} (a restart starts clean)."""
        dest = self.tr / "rl_attempts"
        dest.mkdir(parents=True, exist_ok=True)
        for name, run in self.rl_runs().items():
            for key, kind in (("rl_dir", "config"), ("run_dir", "run")):
                src = run[key]
                if src.exists():
                    target = dest / f"{tag}_{name or 'rl'}_{kind}"
                    k = 2
                    while target.exists():
                        target, k = dest / f"{tag}_{name or 'rl'}_{kind}_{k}", k + 1
                    src.rename(target)

    def signal_check(self, runs: Dict[str, Dict[str, Any]]) -> None:
        """Plan "rl"."signal_check": once every run has its first ``at`` updates, each run's training success must be
        within [success_min, success_max] and its mixed share at least mixed_min; the result is kept in
        state["signal_checks"]; a miss raises SignalCheckFailed.  Checked once per attempt.  Round 12 batch: a bound
        the check leaves out is not checked (RL from the original model: only mixed_min)."""
        check = (self.plan.get("rl") or {}).get("signal_check")
        if not check:
            return
        attempt = int(self.state.get("rl_attempt", 1))
        if any(c.get("attempt") == attempt for c in self.state.get("signal_checks", [])):
            return
        at = int(check.get("at", 25))
        stats = {}
        for name, run in runs.items():
            d = run["run_dir"] / "rollout_data"
            have = {int(f.stem) for f in d.glob("*.jsonl") if f.stem.isdigit()} if d.is_dir() else set()
            if not set(range(1, at + 1)) <= have:
                return
            b = block_stats(d, block=at)[f"1-{at}"]
            lo, hi, mixed = check.get("success_min"), check.get("success_max"), check.get("mixed_min")
            ok = ((lo is None or b["success"] >= float(lo)) and (hi is None or b["success"] <= float(hi))
                  and (mixed is None or b["mixed_share"] >= float(mixed)))
            stats[name] = {k: b[k] for k in ("success", "mixed_share", "episodes", "tasks", "reward_mean")}
            stats[name]["ok"] = bool(ok)
        rec = {"attempt": attempt, "model": str(self.sft_model()), "at": at, "check": dict(check), "runs": stats,
               "ok": all(s["ok"] for s in stats.values()), "utc": now()}
        self.state.setdefault("signal_checks", []).append(rec)
        self.save()
        if not rec["ok"]:
            raise SignalCheckFailed(f"update {at}, start {rec['model']}: " + "; ".join(
                f"{n} success {s['success']:.3f} mixed {s['mixed_share']:.3f}" for n, s in stats.items()))

    def _ppo_runs(self, step: str, endpoint: int, only: Optional[set] = None) -> None:
        """Round 11: every run of plan "rl_runs" at the same time (its render service on 1 card, PPO on 8), up to
        ``endpoint``; a run whose endpoint checkpoint exists is skipped.  A failed run does not stop the others;
        the step fails after all ended if any failed.  q38 D10 (plan rl "keep_full_state" none, off unless set): a run
        with checkpoints is neither resubmitted nor submitted again (no_resume_reason).  q38 D8 (plan
        "endpoint_complete", off unless true): the endpoint checkpoint counts only with its COMPLETE (ckpt_complete)."""
        from . import job_sco

        self.check_endpoint_complete_key()  # q38 D8 (recheck, for a chain resumed past rl_config)
        # a run stopped by a guard stays stopped when the chain is started again (round 12 batch: a restart had
        # submitted the stopped run anew, and taken its ended render service for a dead one)
        stopped_before = set(self.state.get("guard_stops") or {})
        runs = {n: r for n, r in self.rl_runs().items()
                if not self.ckpt_complete(r["run_dir"], endpoint) and (only is None or n in only)  # q38 D8 (gated)
                and n not in stopped_before}
        # q38 D10 (plan rl "keep_full_state" none, off unless set): a run with checkpoints and no trainer job (its job
        # was deleted when the chain stopped) would start again from step 0 over them: not submitted, the user decides
        blocked = {}
        for name, run in list(runs.items()):
            why = None if (run["run_dir"] / "job_rl" / "submission.json").exists() else self.no_resume_reason(run)
            if why:
                blocked[name] = why
                runs.pop(name)
                self.state.setdefault("no_resume", {})[name] = {"reason": why, "at": "start", "utc": now()}
        if blocked:
            self.save()

        def submit_renderer(name: str, d: Path, pool: Optional[str] = None) -> None:
            for f in ("STOP_RENDERER", "renderer_endpoint.txt", "renderer_endpoint.tmp"):
                (d / f).unlink(missing_ok=True)
            job_sco.prepare(d, 1, self.renderer_args(runs[name]), job_dir="job_renderer", pool=pool or self.job_pool(name))
            job_sco.submit(d, job_dir="job_renderer")

        def trainer_pool(d: Path) -> Optional[str]:  # the render service goes where its trainer runs
            prepared = d / "job_rl" / "prepared.json"
            return json.loads(prepared.read_text()).get("pool") if prepared.is_file() else None

        def drop_renderer(d: Path) -> None:  # with renderer_when_trainer_runs: the next trainer gets a new one
            if (d / "job_renderer" / "submission.json").exists():
                (d / "STOP_RENDERER").touch()
                job_sco.delete(d, "job_renderer")
            for f in ("STOP_RENDERER", "renderer_endpoint.txt", "renderer_endpoint.tmp"):
                (d / f).unlink(missing_ok=True)

        def drop_job(d: Path, job_dir: str) -> None:  # an external render service (or a trainer not yet out) has no job
            if (d / job_dir / "submission.json").exists():
                job_sco.delete(d, job_dir)

        def renderer_pool_of(d: Path) -> Optional[str]:  # with renderer_first: the trainer goes where its service runs
            prepared = d / "job_renderer" / "prepared.json"
            return json.loads(prepared.read_text()).get("pool") if prepared.is_file() else None

        for name, run in runs.items():
            d = run["run_dir"]
            d.mkdir(parents=True, exist_ok=True)
            new_trainer = not (d / "job_rl" / "submission.json").exists()
            pool = self.job_pool(name) if new_trainer else None  # a run keeps its first pool (job_pool)
            first = self.renderer_first(run)
            after = self.renderer_after(run)
            lazy = self.renderer_lazy(run, pool)
            qa = self.qa_env(run)  # the QA RL pilot: no render service, a placeholder address for the trainer
            if qa:
                (d / "renderer_endpoint.txt").write_text("none\n")
            if (not (d / "job_renderer" / "submission.json").exists() and not lazy and not after and not qa
                    and external_renderer(d) is None):  # an external service: no sco one
                submit_renderer(name, d, trainer_pool(d) if first and not new_trainer else None)
            if new_trainer and not first:  # renderer_first: the trainer follows once its service is up
                job_sco.prepare(d, 8, self.trainer_args(run, endpoint, pool), job_dir="job_rl", pool=self.job_pool(name))
                job_sco.submit(d, job_dir="job_rl")
            elif lazy and not (d / "job_renderer" / "submission.json").exists():
                # a trainer submitted before the switch, still waiting: its launch script (read when the job starts)
                # gets the longer wait for the render service; the job itself is kept, with its place in the queue
                prepared = d / "job_rl" / "prepared.json"
                old = json.loads(prepared.read_text()) if prepared.is_file() else {}
                if old.get("mode_args") != self.trainer_args(run, endpoint):
                    job_sco.prepare(d, 8, self.trainer_args(run, endpoint), job_dir="job_rl",
                                    pool=old.get("pool") or self.job_pool(name))
            if (after and not (d / "job_renderer" / "submission.json").exists()
                    and external_renderer(d) is None):
                # renderer_after_trainer: the service right behind its trainer, before the next run's trainer
                time.sleep(ORDER_GAP_S)
                submit_renderer(name, d, trainer_pool(d))
                time.sleep(ORDER_GAP_S)
            if run["rl"].get("renderer_workers") and (d / "job_renderer" / "submission.json").exists():
                # a render service submitted before plan rl "renderer_workers" was set, still waiting for its card: its
                # launch script (read when the job starts) gets the new count; the job keeps its place in the queue
                prepared = d / "job_renderer" / "prepared.json"
                old = json.loads(prepared.read_text()) if prepared.is_file() else {}
                if (old.get("mode_args") != self.renderer_args(run)
                        and job_sco.status(d, "job_renderer").get("state") in job_sco.WAITING):
                    job_sco.prepare(d, 1, self.renderer_args(run), job_dir="job_renderer",
                                    pool=old.get("pool") or self.job_pool(name))
        self.mark(step, job_ids={f"{n}/{j}": json.loads((r["run_dir"] / j / "submission.json").read_text())["job_id"]
                                 for n, r in runs.items() for j in ("job_renderer", "job_rl")
                                 if (r["run_dir"] / j / "submission.json").exists()})
        active, ended = dict(runs), {}
        try:
            while active:
                states = {}
                for name, run in list(active.items()):
                    d = run["run_dir"]
                    lazy = self.renderer_lazy(run)
                    first = self.renderer_first(run)
                    after = self.renderer_after(run)
                    ext = external_renderer(d)  # round 12 freeze: a render service outside sco
                    st_ext = self.external_renderer_state(name, d, ext) if ext is not None else None
                    if (first and not (d / "job_rl" / "submission.json").exists()
                            and (d / "renderer_endpoint.txt").is_file()
                            and (st_ext.get("state") == "EXTERNAL" if st_ext is not None else
                                 (d / "job_renderer" / "submission.json").exists()
                                 and job_sco.status(d, "job_renderer").get("state") == "RUNNING")):
                        # renderer_first: the service is up (its address written), now the trainer, in the same pool
                        job_sco.prepare(d, 8, self.trainer_args(run, endpoint), job_dir="job_rl",
                                        pool=renderer_pool_of(d) or self.job_pool(name))
                        job_sco.submit(d, job_dir="job_rl")
                        self.state.setdefault("trainer_after_renderer", {}).setdefault(name, []).append(
                            {"utc": now(),
                             "renderer": (ext["endpoint"] if st_ext is not None else
                                          json.loads((d / "job_renderer" / "submission.json").read_text())["job_id"]),
                             "trainer": json.loads((d / "job_rl" / "submission.json").read_text())["job_id"]})
                        self.save()
                    if (d / "job_rl" / "submission.json").exists():
                        st_rl = job_sco.status(d, "job_rl")
                    else:  # renderer_first: not submitted until its render service is up
                        st_rl = {"state": "AFTER_RENDERER_START", "finished": False}
                    if lazy and st_rl.get("state") == "RUNNING" and not (d / "job_renderer" / "submission.json").exists():
                        # the trainer has its cards: now its render service (in the switch's render pool, else the trainer's)
                        submit_renderer(name, d, self.renderer_pool(run) or trainer_pool(d))
                        self.state.setdefault("renderer_on_trainer_start", {}).setdefault(name, []).append(
                            {"utc": now(), "trainer": st_rl.get("job_id"),
                             "renderer": json.loads((d / "job_renderer" / "submission.json").read_text())["job_id"]})
                        self.save()
                    if st_ext is not None:  # EXTERNAL; EXTERNAL_DOWN (finished) after the failed polls
                        st_r = st_ext
                    elif self.qa_env(run):  # the QA RL pilot: no render service to watch
                        st_r = {"state": "NOT_NEEDED", "finished": False}
                    elif (d / "job_renderer" / "submission.json").exists():
                        st_r = job_sco.status(d, "job_renderer")
                    else:  # renderer_when_trainer_runs: not submitted while the trainer waits for cards
                        st_r = {"state": "AFTER_TRAINER_START", "finished": False}
                    states[f"{name}/rl"], states[f"{name}/renderer"] = st_rl.get("state"), st_r.get("state")
                    self.note_queue(f"{step}/{name}/rl", d, "job_rl", st_rl)
                    self.note_queue(f"{step}/{name}/renderer", d, "job_renderer", st_r)
                    hosts_rl = self.note_hosts(f"{step}/{name}/rl", st_rl)  # plan "record_nodes"
                    hosts_r = self.note_hosts(f"{step}/{name}/renderer", st_r)
                    done_marker = self.endpoint_done(d, endpoint)
                    if done_marker is not None:  # plan "endpoint_race_fix": the endpoint is saved, nothing to retry
                        trainer_gone = self.job_gone(st_rl)
                        grace = 60 * float(self.plan.get("endpoint_race_grace_min", 15))
                        if not trainer_gone and self.clock() - done_marker.stat().st_mtime < grace:
                            continue  # sco does not show the trainer's end yet: wait for it
                        (d / "STOP_RENDERER").touch()
                        ended[name] = (st_rl.get("state") if trainer_gone else
                                       f"endpoint {endpoint} COMPLETE, trainer still {st_rl.get('state')} after "
                                       f"{grace / 60:g} min")
                        active.pop(name)
                        continue
                    problem = self.startup_check(name, run, st_rl)  # round 12: Ray start-up failure or silence
                    if problem:
                        retries = self.state.setdefault("startup_retries", {}).setdefault(name, [])
                        limit = int(self.startup_settings(run)["retries"])
                        if len(retries) < limit:
                            job_sco.delete(d, "job_rl")
                            if lazy:
                                drop_renderer(d)
                            retries.append({"utc": now(), "job_id": st_rl.get("job_id"), "reason": problem,
                                            **({"hosts": hosts_rl} if hosts_rl else {})})
                            job_sco.prepare(d, 8, self.trainer_args(run, endpoint), job_dir="job_rl",
                                            pool=(renderer_pool_of(d) if first else None) or self.job_pool(name))
                            job_sco.submit(d, job_dir="job_rl")
                            retries[-1]["new_job_id"] = json.loads((d / "job_rl" / "submission.json").read_text())["job_id"]
                            self.save()
                            continue
                        if not st_rl.get("finished"):  # silent again after the last resubmission: give up on it
                            (d / "STOP_RENDERER").touch()
                            job_sco.delete(d, "job_rl")
                            ended[name] = f"start-up: {problem} (after {limit} resubmissions)"
                            active.pop(name)
                            continue
                    rl_done = self.job_gone(st_rl)
                    r_done = self.job_gone(st_r)
                    reached = self.ckpt_complete(d, endpoint)  # q38 D8 (gated): with the switch, its COMPLETE
                    used = (0 if self.plan.get("startup_retries_separate")  # start-up resubmissions: their own limit
                            else len((self.state.get("startup_retries") or {}).get(name, [])))
                    crash_stop = self.vision_crash_stop(name, run, st_rl) if rl_done and not reached else None
                    if crash_stop:  # rule 91: stopped as a guard stops a run, instead of a resubmission
                        (d / "STOP_RENDERER").touch()
                        job_sco.delete(d, "job_rl")
                        self.state.setdefault("guard_stops", {})[name] = {"reason": crash_stop, "utc": now()}
                        ended[name] = f"stopped: {crash_stop}"
                        active.pop(name)
                        continue
                    # q38, question 1: a failed prompt group ends the trainer before its endpoint like any other end;
                    # the record names it
                    note = self.trainer_note(d) if rl_done and not reached else None
                    # q38 D10 (plan rl "keep_full_state" none, off unless set): no resubmission once the run has a
                    # checkpoint (no_resume_reason); else the round 12 batch resubmissions below as before
                    no_resume = (self.no_resume_reason(run) if (rl_done and not reached) or (r_done and not rl_done)
                                 else None)
                    # round 12 batch: resume from the last checkpoint
                    if rl_done and not reached and not no_resume and self.take_retry(
                            f"rl/{name}", "trainer", st_rl.get("job_id"),
                            f"trainer ended {st_rl.get('state')}" + (f" ({note})" if note else ""), used, hosts_rl):
                        job_sco.delete(d, "job_rl")
                        if lazy:
                            drop_renderer(d)
                        job_sco.prepare(d, 8, self.trainer_args(run, endpoint), job_dir="job_rl",
                                        pool=(renderer_pool_of(d) if first else None) or self.job_pool(name))
                        job_sco.submit(d, job_dir="job_rl")
                        continue
                    if not rl_done and r_done and not no_resume and self.take_retry(
                            f"rl/{name}", "renderer", st_r.get("job_id"), f"render service ended {st_r.get('state')}", used,
                            hosts_r):
                        if first:  # renderer_first: a new service; the trainer goes too only if it has the dead one's address
                            waiting = (not (d / "job_rl" / "submission.json").exists()
                                       or st_rl.get("state") in job_sco.WAITING)
                            unread = not (d / "renderer_endpoint.txt").exists()
                            pool = renderer_pool_of(d)
                            drop_job(d, "job_renderer")
                            if not (waiting or unread):
                                job_sco.delete(d, "job_rl")  # submitted again once the new service is up
                            submit_renderer(name, d, pool)
                            continue
                        if after:  # renderer_after_trainer: a new service; the trainer goes too only if it has read
                            # the dead one's address, and then first, the service right behind it
                            waiting = st_rl.get("state") in job_sco.WAITING
                            unread = not (d / "renderer_endpoint.txt").exists()
                            drop_job(d, "job_renderer")
                            if not (waiting or unread):
                                job_sco.delete(d, "job_rl")
                                job_sco.prepare(d, 8, self.trainer_args(run, endpoint), job_dir="job_rl",
                                                pool=self.job_pool(name))
                                job_sco.submit(d, job_dir="job_rl")
                                time.sleep(ORDER_GAP_S)
                            submit_renderer(name, d, trainer_pool(d))
                            continue
                        job_sco.delete(d, "job_rl")  # the trainer needs the new render service's address
                        drop_job(d, "job_renderer")
                        for f in ("STOP_RENDERER", "renderer_endpoint.txt", "renderer_endpoint.tmp"):
                            (d / f).unlink(missing_ok=True)
                        if not lazy:
                            job_sco.prepare(d, 1, self.renderer_args(run), job_dir="job_renderer",
                                            pool=self.job_pool(name))
                            job_sco.submit(d, job_dir="job_renderer")
                        job_sco.prepare(d, 8, self.trainer_args(run, endpoint), job_dir="job_rl",
                                        pool=self.job_pool(name))
                        job_sco.submit(d, job_dir="job_rl")
                        continue
                    if rl_done:
                        (d / "STOP_RENDERER").touch()
                        ended[name] = f"{st_rl.get('state')} ({note})" if note else st_rl.get("state")
                        active.pop(name)
                    elif r_done:
                        (d / "STOP_RENDERER").touch()  # the render service died: the trainer cannot go on
                        drop_job(d, "job_rl")
                        ended[name] = f"renderer {st_r.get('state')}"
                        active.pop(name)
                    if no_resume and name in ended and not reached:  # q38 D10: the record says why it stopped
                        ended[name] = f"{ended[name]}; {no_resume}"
                        self.state.setdefault("no_resume", {})[name] = {"reason": no_resume, "ended": ended[name],
                                                                        "utc": now()}
                        self.save()
                for name, run in list(active.items()):  # round 11: the stop conditions (plan rl.guards)
                    if self.endpoint_done(run["run_dir"], endpoint) is not None:
                        continue  # plan "endpoint_race_fix": a run whose endpoint is saved is not stopped by a guard
                    guards = run["rl"].get("guards")
                    logs = sorted((run["run_dir"] / "logs").glob("rl-*.log")) if guards else []
                    texts = [p.read_text(errors="ignore") for p in logs]
                    # q38, P1 decisions 7 and 8 (host memory, generation wait): off unless the guards give them
                    reason = ((host_mem_reason(run["run_dir"] / "logs", guards) if guards else None)
                              or (guard_reason("\n".join(texts), guards) if logs else None)
                              or (gen_slow_reason(texts, guards) if logs else None))
                    if reason:
                        (run["run_dir"] / "STOP_RENDERER").touch()
                        job_sco.delete(run["run_dir"], "job_rl")
                        self.state.setdefault("guard_stops", {})[name] = {"reason": reason, "utc": now()}
                        ended[name] = f"stopped: {reason}"
                        active.pop(name)
                self.stall_watch(active, states)  # q38, question 4: warnings only
                self.watch_checkpoints(active, ended)  # the model line: plan eval "stop_invalid"
                self.repack(runs, active, states)  # round 12 batch: plan rl "renderer_repack"
                self.mark(step, jobs={**states, **{f"{n}/ended": v for n, v in ended.items()}})
                self.signal_check(runs)
                if active:
                    self.sleep(POLL_S)
        finally:
            for run in runs.values():
                (run["run_dir"] / "STOP_RENDERER").touch()
            for _ in range(20):  # the render services exit within a minute of STOP_RENDERER
                if all(job_sco.status(r["run_dir"], "job_renderer").get("finished") for r in runs.values()
                       if (r["run_dir"] / "job_renderer" / "submission.json").exists()):
                    break
                self.sleep(15)
            for run in runs.values():
                for j in ("job_rl", "job_renderer", "job_renderer_next"):  # _next: a renderer_repack move under way
                    if (run["run_dir"] / j / "submission.json").exists():
                        job_sco.delete(run["run_dir"], j)
        stopped = self.state.get("guard_stops") or {}  # stopped by a guard: not a failure of the step
        bad = [f"{n} ({ended.get(n)})" for n, r in runs.items()
               if not self.ckpt_complete(r["run_dir"], endpoint) and n not in stopped]  # q38 D8 (gated)
        bad += [f"{n} (not submitted: {why})" for n, why in blocked.items()]  # q38 D10
        if bad:
            raise ChainError("RL runs without a checkpoint at update " + str(endpoint) + ": " + ", ".join(bad))

    def stop_invalid_rule(self) -> Optional[Dict[str, Any]]:
        """The model line (the user's decision 2 of 2026-10-26, a new switch): plan eval "stop_invalid" ({"set":
        validation set name, default select_by; "max": 0.10}) evaluates every RL checkpoint the evaluate step would
        (every "every" updates) on that set while the runs train, and stops a run whose greedy evaluation has more than
        "max" unreadable turns (evaluation.metrics invalid_rate), as a guard stops it (state guard_stops; its logs and
        checkpoints stay, the evaluate step evaluates the checkpoints it reached).  The training-time stop line on
        sampled answers (rl guards invalid_max) is unchanged."""
        ev = self.plan.get("eval") or {}
        rule = ev.get("stop_invalid")
        if not rule:
            return None
        sets = self.eval_sets()
        name = rule.get("set") or self.plan.get("select_by") or next(iter(sets))
        if name not in sets:
            raise ChainError(f"eval stop_invalid: {name!r} is not one of the eval sets {sorted(sets)}")
        return {"set": name, "dir": sets[name], "max": float(rule.get("max", 0.10)), "every": int(ev.get("every", 50)),
                "single": len(sets) == 1 and not self.plan.get("eval_sets")}

    def watch_checkpoints(self, active: Dict[str, Dict[str, Any]], ended: Dict[str, str]) -> None:
        """One poll of plan eval "stop_invalid" (stop_invalid_rule) over the running RL runs: a saved checkpoint
        (latest_checkpointed_iteration.txt has reached it) gets the evaluate step's own job (the same folder, result
        name and options, so the evaluate step later finds it done or adopts it); a complete result over the line
        stops its run.  A failed evaluation is left to the evaluate step and does not stop anything."""
        rule = self.stop_invalid_rule()
        if not rule or not active:
            return
        from . import job_sco

        options = list((self.plan.get("eval") or {}).get("options") or [])
        watch = self.state.setdefault("checkpoint_watch", {})
        for name, run in list(active.items()):
            d = run["run_dir"]
            try:
                saved = int((d / "checkpoints" / "latest_checkpointed_iteration.txt").read_text().strip())
            except (OSError, ValueError):
                continue
            for s in range(rule["every"], saved + 1, rule["every"]):
                result = f"{name}_{s:03d}" if name else f"v10_rl_{s:03d}"
                if self.plan.get("endpoint_complete") and not self.ckpt_complete(d, s):
                    continue  # q38 D8 (gated): not evaluated before its COMPLETE (a save under way); no record
                rec = watch.setdefault(f"{name}/{s}", {"result": result})
                if rec.get("invalid") is not None or rec.get("failed"):
                    continue
                hf = d / "checkpoints" / f"global_step_{s}" / "actor" / "huggingface"
                ev_run = self.tr / "eval_runs" / (result if rule["single"] else f"{rule['set']}__{result}")
                m = result_metrics(rule["dir"] / result)
                if m is not None:
                    if (ev_run / "job" / "submission.json").exists():
                        job_sco.delete(ev_run)
                    rec.update(invalid=m["invalid_rate"], success=m["success"], utc=now())
                    if m["invalid_rate"] is not None and m["invalid_rate"] > rule["max"]:
                        reason = (f"greedy evaluation of update {s} on {rule['set']}: unreadable turns "
                                  f"{m['invalid_rate']:.3f} > {rule['max']}")
                        (d / "STOP_RENDERER").touch()
                        job_sco.delete(d, "job_rl")
                        self.state.setdefault("guard_stops", {})[name] = {"reason": reason, "utc": now()}
                        ended[name] = f"stopped: {reason}"
                        active.pop(name)
                        break
                    continue
                if not (hf / "config.json").is_file():
                    continue
                if not (ev_run / "job" / "submission.json").exists():
                    ev_run.mkdir(parents=True, exist_ok=True)
                    cards = self.eval_cards()  # q38: as the evaluate step's job of the same checkpoint
                    job_sco.prepare(ev_run, cards, ["eval", str(rule["dir"]), result, str(hf), "-",
                                                    *self.run_eval_options(options, run)], pool=self.job_pool(cards=cards))
                    job_sco.submit(ev_run)
                    rec["job_id"] = json.loads((ev_run / "job" / "submission.json").read_text())["job_id"]
                    continue
                st = job_sco.status(ev_run)
                if self.job_gone(st):
                    job_sco.delete(ev_run)  # without results: submitted once more (it goes on from its results)
                    drop_partial_line(rule["dir"] / result / "results.jsonl")
                    rec["retries"] = rec.get("retries", 0) + 1
                    if rec["retries"] > 1:  # then left to the evaluate step
                        rec["failed"] = st.get("state")
        self.save()

    def startup_settings(self, run: Dict[str, Any]) -> Dict[str, Any]:
        return {**STARTUP_DEFAULTS, **dict(run["rl"].get("startup") or {})}

    def renderer_first(self, run: Dict[str, Any]) -> bool:
        """Round 12 batch (a new switch, the user's decision of 2026-10-21): plan rl "renderer_first": true submits a
        run's render service first and its trainer only once the service is up (running, its address written), so
        eight cards never wait for one.  A failed trainer is resubmitted with the service kept; a service that dies
        before its trainer has read the address is resubmitted alone (a queued trainer keeps its place).  Takes
        precedence over renderer_when_trainer_runs."""
        return bool(run["rl"].get("renderer_first"))

    def renderer_after(self, run: Dict[str, Any]) -> bool:
        """Round 12 batch (a new switch, the user's decision of 2026-10-30): plan rl "renderer_after_trainer":
        {"trainer_wait_s": N} submits a run's trainer and right after it its render service, before the next run's
        trainer, so the chain's own later trainers never queue between a trainer and its service; the trainer waits up
        to N seconds (default 6 hours) for the address.  renderer_first takes precedence over it."""
        return bool(run["rl"].get("renderer_after_trainer")) and not self.renderer_first(run)

    def renderer_lazy(self, run: Dict[str, Any], pool: Optional[str] = None) -> bool:
        """renderer_when_trainer_runs in effect: the render service is submitted once the trainer has its cards."""
        return not self.renderer_after(run) and self.renderer_wait(run, pool) is not None

    def renderer_wait(self, run: Dict[str, Any], pool: Optional[str] = None) -> Optional[int]:
        """Round 12 batch (a new switch): plan rl "renderer_when_trainer_runs": {"trainer_wait_s": N, "pools": [...]}
        submits a run's render service only once its trainer has its cards, so no card is held while the trainer
        waits for a whole node (one busy card on a node keeps every 8-card job off it); the trainer waits up to N
        seconds (default 6 hours) for the service's address.  With "pools", only for a trainer in one of them (where a
        single card is found quickly; ``pool``, else the trainer's prepared job).  A failed trainer's service is stopped
        with it and its next trainer gets a new one.  None: the render service goes with the trainer, as before.
        With renderer_after_trainer: its trainer_wait_s (default 6 hours), whatever the pool."""
        if self.renderer_after(run):
            opt = run["rl"]["renderer_after_trainer"]
            return int((opt if isinstance(opt, dict) else {}).get("trainer_wait_s", RENDERER_WAIT_S))
        opt = run["rl"].get("renderer_when_trainer_runs")
        if not opt or self.renderer_first(run):
            return None
        opt = opt if isinstance(opt, dict) else {}
        if opt.get("pools") is not None:
            if pool is None:
                prepared = run["run_dir"] / "job_rl" / "prepared.json"
                pool = json.loads(prepared.read_text()).get("pool") if prepared.is_file() else None
            if pool not in opt["pools"]:
                return None
        return int(opt.get("trainer_wait_s", RENDERER_WAIT_S))

    def renderer_pool(self, run: Dict[str, Any]) -> Optional[str]:
        """renderer_when_trainer_runs "renderer_pool": the pool for the render services submitted when a trainer starts
        (round 12 batch: zoe-cf-render, kept for render services, so they take no card in the trainers' pools); None:
        the trainer's pool."""
        opt = run["rl"].get("renderer_when_trainer_runs")
        return opt.get("renderer_pool") if isinstance(opt, dict) else None

    def renderer_args(self, run: Dict[str, Any]) -> List[str]:
        """The sco entry script's arguments for a run's render service.  Round 12 batch (a new option, the user's
        request of 2026-10-20): plan rl "renderer_workers": N runs N worker processes (one scene each) taking N
        requests at a time, so the scenes of an update stay loaded (with the default 12, an update of 24 scenes reloads
        a scene file for about every second request); without it the script's default, 12."""
        workers = run["rl"].get("renderer_workers")
        return ["renderer", str(int(workers))] if workers else ["renderer"]

    def repack_settings(self, run: Dict[str, Any]) -> Optional[Dict[str, float]]:
        """Plan rl "renderer_repack": true or {"every_min", "gap_min", "wait_min"} (REPACK_DEFAULTS); None without."""
        opt = run["rl"].get("renderer_repack")
        if not opt:
            return None
        return {k: float(v) for k, v in {**REPACK_DEFAULTS, **(opt if isinstance(opt, dict) else {})}.items()}

    def repack(self, runs: Dict[str, Dict[str, Any]], active: Dict[str, Dict[str, Any]],
               states: Dict[str, Any]) -> None:
        """Round 12 batch (a new switch, the user's decision of 2026-10-21): plan rl "renderer_repack".  The scheduler
        puts a one-card job on a busy machine, but a render service held while its trainer queues for hours outlives
        its neighbours and can be left alone on a machine, which then takes no 8-card job (sco cannot place a job on a
        given machine).  Every "every_min" minutes the chain looks at the pools of its runs whose trainer waits: a
        render service on a machine where every job is such a service (stranded_hosts), while the pool's other busy
        machines have room for them all (repack_room), is moved.  A second service is submitted (job_renderer_next,
        writing NEXT_ENDPOINT); once it runs on one of those machines with the trainer still waiting, its address
        replaces the old one and the old service is deleted, so the trainer keeps its place in the queue and never
        waits for a service.  Otherwise (the trainer got its cards first, the new service landed elsewhere or found no
        card in "wait_min" minutes, the old one ended) the new one is deleted and the old one stays.  At most one move
        per run in "gap_min" minutes; state["renderer_moves"] keeps every try."""
        from . import job_sco

        moves = self.state.setdefault("renderer_moves", {})
        t = self.clock()
        for name, run in runs.items():  # moves under way
            if (run["run_dir"] / "job_renderer_next" / "submission.json").exists():
                self._repack_follow(name, run, states, t, ended=name not in active)
        todo = {n: r for n, r in active.items() if self.repack_settings(r)}
        cands = {}
        for name, run in todo.items():
            d, opt = run["run_dir"], self.repack_settings(run)
            last = (moves.get(name) or [{}])[-1]
            if ((d / "job_renderer_next" / "submission.json").exists() or not (d / "job_rl" / "submission.json").exists()
                    or states.get(f"{name}/rl") not in job_sco.WAITING or states.get(f"{name}/renderer") != "RUNNING"
                    or t - float(last.get("t", float("-inf"))) < opt["gap_min"] * 60):
                continue
            cands[name] = run
        every = min((self.repack_settings(r)["every_min"] for r in todo.values()), default=0) * 60
        if not cands or t - float(self.state.get("repack_checked_t", float("-inf"))) < every:
            return
        self.state["repack_checked_t"] = t
        views: Dict[Optional[str], Optional[Dict[str, Any]]] = {}
        for name, run in cands.items():
            d = run["run_dir"]
            pool = json.loads((d / "job_renderer" / "prepared.json").read_text()).get("pool")
            if pool not in views:
                views[pool] = job_sco.pool_view(pool)
            view = views[pool]
            old = json.loads((d / "job_renderer" / "submission.json").read_text())["job_id"]
            host = next((h for h, jobs in (view or {}).get("hosts", {}).items() if any(j["job_id"] == old for j in jobs)),
                        None)
            if not view or host not in stranded_hosts(view):
                continue
            room = repack_room(view, host)
            if sum(room.values()) < len(view["hosts"][host]):
                continue
            for f in (NEXT_ENDPOINT, NEXT_ENDPOINT[:-4] + ".tmp"):
                (d / f).unlink(missing_ok=True)
            workers = run["rl"].get("renderer_workers") or 12
            job_sco.prepare(d, 1, ["renderer", str(int(workers)), NEXT_ENDPOINT], job_dir="job_renderer_next", pool=pool)
            job_sco.submit(d, job_dir="job_renderer_next")
            new = json.loads((d / "job_renderer_next" / "submission.json").read_text())["job_id"]
            moves.setdefault(name, []).append({"utc": now(), "t": t, "from_job": old, "from_host": host,
                                               "room": sorted(room), "to_job": new, "result": None})
        self.save()

    def _repack_follow(self, name: str, run: Dict[str, Any], states: Dict[str, Any], t: float,
                       ended: bool = False) -> None:
        """A move under way (see repack): commit it, cancel it, or wait."""
        from . import job_sco

        d = run["run_dir"]
        opt = self.repack_settings(run) or {k: float(v) for k, v in REPACK_DEFAULTS.items()}
        rec = self.state.setdefault("renderer_moves", {}).setdefault(name, [{"t": t, "from_job": None, "room": []}])[-1]
        st = job_sco.status(d, "job_renderer_next")
        receipt = d / "job_renderer" / "submission.json"
        current = json.loads(receipt.read_text())["job_id"] if receipt.exists() else None
        nxt = d / NEXT_ENDPOINT
        reason = None
        if ended:
            reason = "the run ended"
        elif current != rec.get("from_job") or states.get(f"{name}/renderer") != "RUNNING":
            reason = "the old render service ended or was replaced meanwhile"
        elif states.get(f"{name}/rl") not in job_sco.WAITING:
            reason = "the trainer got its cards first (the old render service serves it)"
        elif self.job_gone(st):
            reason = f"the new render service ended {st.get('state')}"
        elif st.get("state") == "RUNNING" and nxt.is_file() and nxt.read_text().strip():
            rows = job_sco.job_hosts(str(st.get("job_id")))
            rec["to_host"] = rows[0][1] if rows else None
            if rec["to_host"] not in rec.get("room", []):
                reason = f"the new render service landed on {rec['to_host']}, not on a busy machine with room"
            elif job_sco.status(d, "job_rl").get("state") not in job_sco.WAITING:
                reason = "the trainer got its cards first (the old render service serves it)"
            else:
                nxt.replace(d / "renderer_endpoint.txt")  # the trainer reads the address when it starts
                gone = job_sco.delete(d, "job_renderer")
                if receipt.exists():  # not deleted: kept aside for a look by hand, the new receipt takes its place
                    receipt.rename(receipt.with_name(f"submission_{current}_not_deleted.json"))
                for f in ("submission.json", "prepared.json"):
                    (d / "job_renderer_next" / f).replace(d / "job_renderer" / f)
                rec.update(result="moved", old_deleted=(gone or {}).get("delete_rc") == 0, done_utc=now())
                self.save()
                return
        elif t - float(rec.get("t", t)) > opt["wait_min"] * 60:
            reason = f"no card for the new render service in {opt['wait_min']:g} minutes"
        if reason:
            job_sco.delete(d, "job_renderer_next")
            for f in (NEXT_ENDPOINT, NEXT_ENDPOINT[:-4] + ".tmp"):
                (d / f).unlink(missing_ok=True)
            rec.update(result=f"cancelled: {reason}", done_utc=now())
            self.save()

    def trainer_args(self, run: Dict[str, Any], endpoint: int, pool: Optional[str] = None) -> List[str]:
        """The sco entry script's arguments for a run's trainer (with the switch: how long it waits for its render
        service; without it the script's default, an hour)."""
        args = ["rl", str(run["rl_dir"]), str(endpoint)]
        wait = self.renderer_wait(run, pool)
        return args + [str(wait)] if wait is not None else args

    def startup_check(self, name: str, run: Dict[str, Any], st: Dict[str, Any]) -> Optional[str]:
        """Round 12: startup_problem for the run's current trainer job (its logs since its submission; silence
        counted from the later of its last log write and the first poll that saw it running)."""
        d = run["run_dir"]
        receipt = d / "job_rl" / "submission.json"
        if not receipt.exists():
            return None
        sub = json.loads(receipt.read_text())
        logs = job_logs(d, "rl", sub.get("utc"))
        text = "\n".join(p.read_text(errors="ignore") for p in logs)
        quiet = None
        if st.get("state") == "RUNNING":
            seen = self.state.setdefault("startup_seen_running", {})
            key = str(st.get("job_id") or sub.get("job_id"))
            seen.setdefault(key, self.clock())
            marks: Optional[List[float]] = [seen[key]] + [p.stat().st_mtime for p in logs]
            if self.renderer_wait(run) is not None:  # waiting for its render service is not start-up silence
                address = d / "renderer_endpoint.txt"
                marks = marks + [address.stat().st_mtime] if address.exists() else None
            quiet = self.clock() - max(marks) if marks else None
        return startup_problem(text, st.get("state"), bool(st.get("finished")), quiet,
                               float(self.startup_settings(run)["stall_minutes"]) * 60)

    def _ppo(self, step: str, endpoint: int, suffix: str = "") -> None:
        """Render service (1 card) + PPO (8 cards) to ``endpoint``; resumes from the latest checkpoint."""
        from . import job_sco

        self.check_endpoint_complete_key()  # q38 D8 (recheck, for a chain resumed past rl_config)
        run = self.tr / "rl_run"
        run.mkdir(parents=True, exist_ok=True)
        jr, jl = "job_renderer" + suffix, "job_rl" + suffix
        if not (run / jr / "submission.json").exists():
            for f in ("STOP_RENDERER", "renderer_endpoint.txt", "renderer_endpoint.tmp"):
                (run / f).unlink(missing_ok=True)
            job_sco.prepare(run, 1, ["renderer"], job_dir=jr, pool=self.plan.get("pool"))
            job_sco.submit(run, job_dir=jr)
        if not (run / jl / "submission.json").exists():
            job_sco.prepare(run, 8, ["rl", str(self.tr / "rl"), str(endpoint)], job_dir=jl, pool=self.plan.get("pool"))
            job_sco.submit(run, job_dir=jl)
        self.mark(step, job_ids={d: json.loads((run / d / "submission.json").read_text())["job_id"] for d in (jr, jl)})

        def stop_renderer() -> None:
            (run / "STOP_RENDERER").touch()

        try:
            self.wait_jobs(step, {"renderer": lambda: job_sco.status(run, jr),
                                  "rl": lambda: job_sco.status(run, jl)}, "rl", on_finish=stop_renderer)
        finally:
            stop_renderer()
            for _ in range(20):  # the render service exits within a minute of STOP_RENDERER
                if job_sco.status(run, jr).get("finished"):
                    break
                self.sleep(15)
            job_sco.delete(run, jl)
            job_sco.delete(run, jr)
        if not self.ckpt_complete(run, endpoint):  # q38 D8 (gated): with the switch, its COMPLETE
            raise ChainError(f"no checkpoint at update {endpoint}")

    def extend_runs(self) -> Dict[str, Dict[str, Any]]:
        """Round 12 batch: the RL runs with an extension rule (plan rl "extend")."""
        if not self.plan.get("rl_runs"):
            return {}
        return {n: r for n, r in self.rl_runs().items() if (r["rl"].get("extend") or {}).get("to")}

    def rl_extend(self) -> None:
        runs = self.extend_runs()
        if runs:  # round 12 batch: per run, on the validation set
            self._extend_by_validation(runs)
            return
        target = self.plan.get("extend_to")
        if not target:
            self.mark("rl_extend", note="not planned")
            return
        decision = self.state["steps"]["rl_extend"].get("decision")
        if decision is None:  # decided once, at the endpoint; a resumed chain keeps that decision
            logs = sorted((self.tr / "rl_run" / "logs").glob("rl-*.log"))
            val = rl_progress("\n".join(p.read_text(errors="ignore") for p in logs))["val_success"]
            keep = keep_training(val)
            decision = {"val_success": val, "keep_training": keep, "extend_to": int(target) if keep else None}
            self.mark("rl_extend", decision=decision)
        if decision["extend_to"]:
            self._ppo("rl_extend", int(decision["extend_to"]), suffix="_ext")

    def _extend_by_validation(self, runs: Dict[str, Dict[str, Any]]) -> None:
        step = self.state["steps"]["rl_extend"]
        decisions = step.get("decisions")
        if decisions is None:  # decided once; a resumed chain keeps the decisions
            sets = self.eval_sets()
            select = self.plan.get("select_by") or next(iter(sets))
            vdir = sets[select]
            every = int((self.plan.get("eval") or {}).get("every", 50))
            end = int(self.plan["endpoint"])
            options = list((self.plan.get("eval") or {}).get("options") or [])
            jobs = {}
            for name, run in runs.items():
                run_options = self.run_eval_options(options, run)
                for s in range(every, end + 1, every):
                    hf = run["run_dir"] / "checkpoints" / f"global_step_{s}" / "actor" / "huggingface"
                    if hf.is_dir():
                        jobs[f"{select}__{name}_{s:03d}"] = (vdir, f"{name}_{s:03d}", str(hf), None, run_options)
            self.eval_jobs("rl_extend", jobs)  # the same results the evaluate step would write
            decisions = {}
            for name, run in runs.items():
                rule = run["rl"]["extend"]
                vals = {s: success_rate(vdir / f"{name}_{s:03d}") for s in range(every, end + 1, every)}
                vals = {s: v for s, v in vals.items() if v is not None}
                last, ref = vals.get(end), vals.get(int(rule.get("vs", end - 100)))
                keep = (last is not None and ref is not None and last >= max(vals.values())
                        and last - ref >= float(rule.get("min_gain", 0.02)))
                decisions[name] = {"set": select, "val": {str(k): v for k, v in vals.items()}, "rule": dict(rule),
                                   "extend_to": int(rule["to"]) if keep else None}
            self.mark("rl_extend", decisions=decisions)
        targets = {n: d["extend_to"] for n, d in decisions.items() if d.get("extend_to")}
        if targets:
            self._ppo_runs("rl_extend", max(targets.values()), only=set(targets))

    def final_update(self, run_name: Optional[str] = None) -> int:
        step = self.state["steps"].get("rl_extend", {})
        per_run = (step.get("decisions") or {}).get(run_name) if run_name is not None else None
        if per_run and per_run.get("extend_to"):  # round 12 batch: a run continued past the endpoint
            return int(per_run["extend_to"])
        decision = step.get("decision") or {}
        return int(decision.get("extend_to") or self.plan["endpoint"])

    def evaluate(self) -> None:
        ev = self.plan.get("eval")
        sets = self.eval_sets()
        if not ev or not (sets or self.plan.get("qa_eval")):  # qa_eval alone: QA of models evaluated elsewhere
            self.mark("evaluate", note="not planned")
            return
        every = int(ev.get("every", 50))
        options = list(ev.get("options") or [])
        self.check_endpoint_complete_key()  # q38 D8 (gated)
        gated = bool(self.plan.get("endpoint_complete"))  # q38 D8: only checkpoints with their COMPLETE
        models: Dict[str, Tuple[str, Optional[str], Sequence[str]]] = {}
        rl_names: List[str] = []
        incomplete: List[str] = []  # q38 D8: planned checkpoints of runs not stopped by a guard, without COMPLETE
        for run_name, run in ({} if self.plan.get("eval_only") or self.plan.get("sft_only") else self.rl_runs()).items():
            ckpts = run["run_dir"] / "checkpoints"
            run_options = self.run_eval_options(options, run)
            for s in range(every, self.final_update(run_name or None) + 1, every):
                name = f"{run_name}_{s:03d}" if run_name else f"v10_rl_{s:03d}"
                hf = ckpts / f"global_step_{s}" / "actor" / "huggingface"
                guard_stopped = run_name in (self.state.get("guard_stops") or {})
                if guard_stopped and not (self.ckpt_complete(run["run_dir"], s) if gated else hf.is_dir()):
                    continue  # a run stopped by a guard: the checkpoints it reached (q38 D8: with COMPLETE)
                if gated and not guard_stopped and not self.ckpt_complete(run["run_dir"], s):
                    incomplete.append(f"{name} ({ckpts / f'global_step_{s}'})")
                models[name] = (str(hf), None, run_options)
                rl_names.append(name)
        if incomplete:  # q38 D8 (gated): before any evaluation job is submitted
            raise ChainError("plan endpoint_complete: planned RL checkpoints without their COMPLETE marker (a save "
                             "that did not finish, or a folder removed): " + ", ".join(incomplete))
        models.update({name: (m["model"], m.get("prompt_format"), list(m.get("options", options)))
                       for name, m in (ev.get("models") or {}).items()})
        single = len(sets) == 1 and not self.plan.get("eval_sets")  # the legacy layout: run names without the set
        jobs = {(name if single else f"{set_name}__{name}"): (eval_dir, name, model, prompt_format, opts)
                for set_name, eval_dir in sets.items() for name, (model, prompt_format, opts) in models.items()}
        extra = {k: Path(v) for k, v in (ev.get("extra_sets") or {}).items()}  # round 11: sets only variants use
        jobs.update(self.qa_jobs(models))  # Qwen3 main line: plan "qa_eval"
        jobs.update(self.variant_jobs(ev, {**sets, **extra}, models, rl_names))
        self.eval_jobs("evaluate", jobs)
        self.tables()
        if self.plan.get("retain") == "best_and_last":  # round 12 batch: disk
            self.retain()

    def retain(self) -> None:
        """Delete the checkpoints the plan's retention rule does not keep (see the module docstring)."""
        import shutil

        sets = self.eval_sets()
        select = self.plan.get("select_by") or next(iter(sets))
        every = int((self.plan.get("eval") or {}).get("every", 50))
        done: Dict[str, Any] = {}
        tr = self.tr.resolve()

        def remove(path: Path) -> None:
            if tr not in path.resolve().parents:  # never outside this chain's folder
                raise ChainError(f"retention refused to delete {path} (outside {tr})")
            shutil.rmtree(path) if path.is_dir() else path.unlink()

        if not (self.plan.get("eval_only") or self.plan.get("sft_only")):
            for name, run in (self.rl_runs() if self.plan.get("rl_runs") else {}).items():
                ckpts = sorted(int(p.name.split("_")[-1]) for p in (run["run_dir"] / "checkpoints").glob("global_step_*")
                               if p.name.split("_")[-1].isdigit())
                if not ckpts:
                    continue
                vals = {s: success_rate(sets[select] / f"{name}_{s:03d}") for s in ckpts if s % every == 0}
                if not vals or any(v is None for v in vals.values()) or set(vals) != set(ckpts):
                    done[name] = {"skipped": "not every checkpoint has a validation result"}
                    continue
                best = max(vals, key=lambda s: (vals[s], -s))
                keep = {best, max(ckpts)}
                gone = [s for s in ckpts if s not in keep]
                for s in gone:
                    remove(run["run_dir"] / "checkpoints" / f"global_step_{s}")
                done[name] = {"kept": sorted(keep), "deleted": gone, "best": best}
        pick = (self.state["steps"].get("pick_sft", {}).get("decision") or {}).get("model")
        for group in self.sft_groups() if self.plan.get("sft_groups") else []:
            model = self.lf_dir(group) / "model"
            if not pick or not model.is_dir() or Path(pick).parent.resolve() != model.resolve():
                continue  # an SFT this chain did not train, or not the picked group
            gone = []
            for epoch, path in epoch_checkpoints(model):
                if path.resolve() != Path(pick).resolve():
                    remove(path)
                    gone.append(epoch)
            for weights in list(model.glob("*.safetensors")) + list(model.glob("*.safetensors.index.json")):
                remove(weights)
            done[f"sft_{group}"] = {"kept": Path(pick).name, "deleted_epochs": gone}
        self.state["retained"] = done
        self.save()

    def variant_jobs(self, ev: Dict[str, Any], sets: Dict[str, Path],
                     models: Dict[str, Tuple[str, Optional[str], Sequence[str]]],
                     rl_names: Sequence[str]) -> Dict[str, Tuple[Path, str, str, Optional[str], Sequence[str]]]:
        """Round 11: extra runs of listed models with other options (plan "eval"."variants"), e.g. sampled."""
        pick = (self.state["steps"].get("pick_sft", {}).get("decision") or {})
        jobs = {}
        for v in ev.get("variants") or []:
            names: List[str] = []
            for m in v.get("models") or []:
                if m == "rl":
                    names += list(rl_names)
                elif m == "sft_pick":
                    if pick.get("best"):
                        names.append(pick["best"])
                else:
                    names.append(m)
            for name in names:
                if name in models:
                    model, prompt_format, _ = models[name]
                elif pick.get("best") == name:
                    model, prompt_format = pick["model"], None
                elif self.sft_epoch_model(name) is not None:  # round 11: an SFT epoch checkpoint by result name
                    model, prompt_format = str(self.sft_epoch_model(name)), None
                else:
                    raise ChainError(f"variant {v.get('suffix')}: no model named {name}")
                for set_name in v.get("sets") or list(sets):
                    result = name + v["suffix"]
                    jobs[f"{set_name}__{result}"] = (sets[set_name], result, model, prompt_format, list(v.get("options") or []))
        return jobs

    def sft_epoch_model(self, name: str) -> Optional[Path]:
        """The checkpoint of an SFT epoch by its result name ("sft_<group>_e<k>", "sft_e<k>" for the single group)."""
        for group in self.sft_groups():
            prefix = f"sft_{group}_e" if group else "sft_e"
            if name.startswith(prefix) and name[len(prefix):].isdigit():
                found = dict(epoch_checkpoints(self.lf_dir(group) / "model"))
                return found.get(int(name[len(prefix):]))
        return None

    # -------------------------------------------------------------- driver
    def run(self) -> int:
        os.environ.update(self.job_env())  # the model line: read by job_sco.prepare (PASS_ENV) and submit
        self.state["chain_pid"] = os.getpid()
        self.state["state"] = "running"
        self.save()
        for step in STEPS:
            info = self.state["steps"][step]
            if info.get("state") == "done":
                continue
            if self.plan.get("eval_only") and step not in EVAL_ONLY_STEPS:  # round 12: evaluation of existing models
                self.mark(step, state="done", note="not planned (eval_only)")
                continue
            if self.plan.get("sft_only") and step in RL_STEPS:  # round 12 batch: SFT and its evaluation only
                self.mark(step, state="done", note="not planned (sft_only)")
                continue
            if self.plan.get("rl_start_model") and step in SFT_STEPS:  # the model line: RL from a given model
                self.mark(step, state="done", note="not planned (rl_start_model)")
                continue
            self.mark(step, state="running", started_utc=now(), error=None)
            try:
                getattr(self, step)()
            except (Exception, SystemExit) as exc:  # stop the chain, keep everything for the post-mortem
                self.mark(step, state="failed", ended_utc=now(), error=f"{type(exc).__name__}: {exc}")
                self.state["state"] = "failed"
                self.save()
                return 1
            self.mark(step, state="done", ended_utc=now())
        self.state["state"] = "done"
        self.save()
        return 0


def render_markdown(state: Dict[str, Any]) -> str:
    zh = {"pending": "未开始", "running": "进行中", "done": "完成", "failed": "失败"}
    lines = [f"# v10 训练进度（更新于 {state.get('updated_utc', '')} UTC）", "",
             f"整体状态：**{zh.get(state.get('state', ''), state.get('state', ''))}**", "",
             "| 步骤 | 卡数 | 状态 | 开始（UTC） | 结束（UTC） | sco 任务 | 说明 |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for s in STEPS:
        i = state["steps"].get(s, {})
        jobs = ", ".join(f"{k} {v}" for k, v in (i.get("job_ids") or {}).items())
        if not jobs and i.get("jobs"):
            running = [k for k, v in i["jobs"].items() if v == "RUNNING"]
            jobs = f"{len(running)} 个在跑，排队 {i['jobs'].get('queued', 0)}" if s in ("sft_eval", "evaluate") else \
                ", ".join(f"{k} {v}" for k, v in i["jobs"].items())
        note = i.get("error") or i.get("note") or ""
        if not note and i.get("decision"):
            d = i["decision"]
            if s == "rl_extend":
                to = d.get("extend_to")
                note = (f"验证成功率没有比之前最好的低 10 个百分点以上，续训到 {to} 次" if to
                        else "验证成功率比之前最好的低 10 个百分点以上，不续训")
            elif s == "pick_sft":
                note = f"按 {d.get('select_by')} 挑出 {d.get('best')}（成功率 {(d.get('scores') or {}).get(d.get('best'))}）"
        lines.append(f"| {STEP_ZH[s]} | {CARDS.get(s, 'CPU')} | {zh.get(i.get('state'), i.get('state'))} | "
                     f"{i.get('started_utc', '')} | {i.get('ended_utc', '')} | {jobs} | {note} |")
    sft = state.get("sft") or {}
    if sft:
        lines += ["", f"**SFT：** 第 {sft.get('current_steps')} / {sft.get('total_steps')} 步（epoch {sft.get('epoch')}），"
                      f"训练损失 {sft.get('loss')}，验证损失 {sft.get('eval_loss')}（第 {sft.get('eval_at_step')} 步），"
                      f"预计剩余 {sft.get('remaining_time')}"]
    for g, sft in (state.get("sft_groups") or {}).items():
        if sft:
            lines += ["", f"**SFT（{g}）：** 第 {sft.get('current_steps')} / {sft.get('total_steps')} 步（epoch {sft.get('epoch')}），"
                          f"训练损失 {sft.get('loss')}，验证损失 {sft.get('eval_loss')}（第 {sft.get('eval_at_step')} 步），"
                          f"预计剩余 {sft.get('remaining_time')}"]
    pick = state["steps"].get("pick_sft", {}).get("decision")
    if pick:
        lines += ["", f"**SFT 各检查点在 {pick['select_by']} 上的成功率：** "
                      + "，".join(f"{n} {v:.3f}" for n, v in (pick.get("scores") or {}).items() if v is not None)
                      + f"；选 **{pick['best']}** 作为 RL 起点"]
    for name, rl in (state.get("rl_runs") or {}).items():
        lines += ["", f"**RL {name}：** 已完成 {rl.get('last_update')} 次更新；最近一次更新的训练成功率 {rl.get('train_success_last')}，"
                      f"最近 10 次平均 {rl.get('train_success_mean_last10')}；每次更新约 {rl.get('seconds_per_update_mean_last10')} 秒"]
        blocks = rl.get("blocks") or {}
        if blocks:
            fmt = lambda v, p=3: "—" if v is None else f"{v:.{p}f}"  # noqa: E731
            lines += ["", "| 更新 | 训练成功率 | 有成有败的题 | 每条轨迹的总奖励 | 熵 | KL（对起点模型） | 每次更新的策略变化 "
                          "| clip 比例 | 梯度大小 | 每次更新秒数 | 格式错误 | 每次更新：保留 / 丢掉（全成功、全失败）/ 补抽 / 缺 |",
                      "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
            for label, b in blocks.items():
                filt = ("—" if b.get("kept") is None else
                        f"{fmt(b.get('kept'), 1)} / {fmt(b.get('dropped_all_success'), 1)}、{fmt(b.get('dropped_all_fail'), 1)} / "
                        f"{fmt(b.get('refilled'), 1)} / {fmt(b.get('shortfall'), 1)}")
                lines.append(f"| {label}（{b.get('updates')} 次） | {fmt(b.get('success'))} | {fmt(b.get('mixed_share'))}"
                             f"（{b.get('tasks')} 题） | {fmt(b.get('reward_mean'))} | {fmt(b.get('entropy'))} | "
                             f"{fmt(b.get('kl'), 5)} | {fmt(b.get('ppo_kl'), 5)} | {fmt(b.get('clip'), 4)} | "
                             f"{fmt(b.get('grad_norm'), 2)} | {fmt(b.get('seconds'), 0)} | {fmt(b.get('invalid'))} | {filt} |")
        fam = rl.get("family_success") or {}
        if fam:
            families = sorted({f for b in fam.values() for f in b})
            lines += ["", "| 更新 | " + " | ".join(families) + " |", "| --- | " + " | ".join("---" for _ in families) + " |"]
            for label, cells in fam.items():
                lines.append(f"| {label} | " + " | ".join(
                    f"{cells[f]['success']:.2f}（{cells[f]['episodes']}）" if f in cells else "—" for f in families) + " |")
    for name, g in (state.get("guard_stops") or {}).items():
        lines += ["", f"**RL {name} 被自动停止**（{g.get('utc')}）：{g.get('reason')}"]
    for name, ws in (state.get("stall_warnings") or {}).items():  # q38, question 4: warnings only
        w = ws[-1] if ws else None
        if w and (state.get("update_seen") or {}).get(name, {}).get("update") == w.get("update"):  # still stuck
            lines += ["", f"**RL {name} 可能卡住（只告警，不停）**（{w.get('utc')}，第 {len(ws)} 条）：{w.get('warning')}；"
                          f"采样器的等待告警 {w.get('sampler_warnings')} 条" +
                          (f"，最近一条：{w['last_sampler_warning']}" if w.get("last_sampler_warning") else "")]
    for name, d in ((state["steps"].get("rl_extend") or {}).get("decisions") or {}).items():
        vals = "，".join(f"{k} 次 {v:.3f}" for k, v in (d.get("val") or {}).items())
        lines += ["", f"**RL {name} 是否接着训**（{d.get('set')}：{vals}）："
                      + (f"接着训到 {d['extend_to']} 次" if d.get("extend_to") else "不接着训")]
    for name, r in (state.get("retained") or {}).items():
        lines += ["", f"**保留规则 {name}：** " + (r["skipped"] if r.get("skipped") else
                                                    f"留 {r.get('kept')}，删 {r.get('deleted', r.get('deleted_epochs'))}")]
    queue = state.get("queue") or {}
    if queue:
        lines += ["", "| 任务 | sco 任务 | 池 | 排队（分钟） | 状态 |", "| --- | --- | --- | --- | --- |"]
        for job_id, q in sorted(queue.items(), key=lambda kv: kv[1].get("created") or ""):
            lines.append(f"| {q.get('what')} | {job_id} | {q.get('pool')} | {round((q.get('queued_s') or 0) / 60)} | "
                         f"{'已开始' if q.get('started') else '排队中'} |")
    for key, retries in (state.get("job_retries") or {}).items():
        for k, r in enumerate(retries, 1):
            lines += ["", f"**{key} 失败，第 {k} 次自动重新提交**（{r.get('utc')}）：{r.get('job_id')}；原因：{r.get('reason')}"]
    for name, retries in (state.get("startup_retries") or {}).items():
        for k, r in enumerate(retries, 1):
            lines += ["", f"**RL {name} 启动失败，第 {k} 次自动重新提交**（{r.get('utc')}）：{r.get('job_id')} → "
                          f"{r.get('new_job_id')}；原因：{r.get('reason')}"]
    for name, ms in (state.get("renderer_moves") or {}).items():
        for m in ms:
            result = m.get("result")
            lines += ["", f"**RL {name} 的渲染服务挪机器**（{m.get('utc')}）：{m.get('from_job')}（{m.get('from_host')}，"
                          f"机器上只剩等卡训练的渲染服务）→ {m.get('to_job')}（{m.get('to_host') or '还没放上'}）；"
                          + ("已挪走" if result == "moved" else f"没挪：{result[len('cancelled: '):]}" if result
                             else "进行中")]
    for c in state.get("signal_checks") or []:
        lines += ["", f"**第 {c['attempt']} 次 RL 的信号检查（第 {c['at']} 次更新，起点 {c['model']}）：**"
                      f"{'通过' if c['ok'] else '没通过'}；" + "；".join(
                          f"{n} 训练成功率 {s['success']:.3f}、有成有败的题 {s['mixed_share']:.3f}"
                          f"{'' if s['ok'] else '（不满足）'}" for n, s in c["runs"].items())]
    rl = state.get("rl") or {}
    if rl:
        val = "，".join(f"{s} 次：{v:.3f}" for s, v in rl.get("val_success") or [])
        lines += ["", f"**RL：** 已完成 {rl.get('last_update')} 次更新；最近一次更新的训练成功率 {rl.get('train_success_last')}，"
                      f"最近 10 次平均 {rl.get('train_success_mean_last10')}；每次更新约 {rl.get('seconds_per_update_mean_last10')} 秒",
                  "", f"验证成功率（验证集每题轨迹的平均）：{val or '还没有'}"]
        if rl.get("val_keep_training") is not None:
            lines.append(f"按续训规则（最后一次比之前最好的低 10 个百分点以上才停）：{'接着训' if rl['val_keep_training'] else '停'}")
    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--plan", required=True, type=Path)
    s = sub.add_parser("status")
    s.add_argument("--dir", required=True, type=Path)
    args = ap.parse_args(argv)
    if args.cmd == "run":
        return Chain(json.loads(args.plan.read_text())).run()
    state = json.loads((args.dir / "progress.json").read_text())
    print(render_markdown(state))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
