"""k_qa1127 (2026-11-27): what the training chain (VAGEN-Lite-q38mx at the plan's commit 066e03ba) would submit for the
eval_only plan PLAN, without submitting anything and without writing a file.  k_item7/evalplan/dryrun_mainrl_qa.py
(the main RL probe / P0 dry run, itself after k_c0evals/dryrun_c0evals.py and vagen/q38/base_zs/dryrun.py) with three
changes: the default worktree is VAGEN-Lite-q38mx (a2e069ca and later have qa_eval no_stack_dump); the GPU-h
estimate is per benchmark (EASI-8 jobs included); the chain folder may already exist when it holds only plan.json
(the prepared folder q38/runs/<name>/plan.json, byte-identical to PLAN) -- anything else in it is a problem.

    cd /mnt/umm/users/yinbaiqiao/VAGEN-Lite-q38mx && VAGEN_LITE_WORKTREE=$PWD \
      /mnt/umm/users/yinbaiqiao/.conda/envs/vagen-lite/bin/python -I -B dryrun_qa1127.py PLAN [--no-pool] [--restart]

The Chain is built from a copy of the plan whose "tr" is a folder that never exists (Chain.__init__ only reads its
progress.json); save / mark / tables are no-ops and eval_jobs only records the jobs; the chain's own check_code and
evaluate step run.  For each job: cards, the job script arguments as eval_jobs hands them to job_sco.prepare, the pool
from the chain's own job_pool, and the sco job name job_sco.submit would give.  ONE read-only sco job listing (skipped
with --no-pool) for the name check.
Checks (any failing one -> "DRY RUN NOT OK"): result names start with q38; result folders under the plan's chain folder
and absent; the chain folder absent or holding only plan.json identical to PLAN; every weight folder has config.json
(model_type qwen3_5), the index and every shard it names, a processor or preprocessor config; an RL folder's step has
COMPLETE = its step; no item of any q38/offload/specs/*.json covers a weight folder or a file inside it; no unfinished
sco job carries one of the job names."""
from __future__ import annotations

import glob
import json
import os
import re
import sys
from pathlib import Path

WT = os.environ.get("VAGEN_LITE_WORKTREE", "/mnt/umm/users/yinbaiqiao/VAGEN-Lite-q38mx")
sys.path.insert(0, WT)
from data_gen.interiorgs_v10 import job_sco, train_chain as T  # noqa: E402

SPECS = "/mnt/umm/users/yinbaiqiao/q38/offload/specs/*.json"
# measured job lengths in hours (job start -> qa_exit.json, including model load), C0 e5 checkpoint-770 (low) and the
# base Qwen3.8-27B (high; it writes long answers, the SFT / RL weights short ones) where the base value is plausible:
# q38-c0e5-easi / -easi2 / -probe, q38-mainrl-qa(2), q38-base-zs-easi.  GPU-h = hours x cards.
EST_H = {"probe": (0.16, 0.35), "p0": (0.40, 0.72),
         "vsi_bench": (3.18, 3.28), "mmsi_bench": (2.47, 3.0), "mindcube_tiny": (0.53, 1.0),
         "viewspatial": (1.48, 1.61), "site_image": (2.51, 4.55), "site_video": (3.34, 3.38), "blink": (0.34, 0.49),
         "3dsrbench": (1.05, 1.5), "embspatial": (0.32, 0.40)}


def inside(a: Path, b: Path) -> bool:
    """a is b or below b."""
    return a == b or b in a.parents


def weight_problems(name: str, model: str) -> list:
    p, out = Path(model), []
    cfg = p / "config.json"
    if not cfg.is_file():
        return [f"{name}: no config.json in {p}"]
    mt = json.loads(cfg.read_text()).get("model_type")
    if mt != "qwen3_5":
        out.append(f"{name}: config.json model_type {mt}, not qwen3_5")
    idx = p / "model.safetensors.index.json"
    if not idx.is_file():
        out.append(f"{name}: no model.safetensors.index.json")
    else:
        shards = sorted(set(json.loads(idx.read_text())["weight_map"].values()))
        miss = [s for s in shards if not (p / s).is_file()]
        if miss:
            out.append(f"{name}: shards missing {miss}")
    if not ((p / "processor_config.json").is_file() or (p / "preprocessor_config.json").is_file()):
        out.append(f"{name}: no processor_config.json / preprocessor_config.json")
    if p.name == "huggingface" and p.parent.name == "actor":
        step_dir = p.parent.parent
        m = re.fullmatch(r"global_step_(\d+)", step_dir.name)
        done = step_dir / "COMPLETE"
        got = done.read_text().strip() if done.is_file() else None
        if not m or got != m.group(1):
            out.append(f"{name}: {done} is {got!r}, not the step {m.group(1) if m else '?'}")
    return out


def offload_problems(name: str, model: str) -> tuple:
    target, hits, seen = Path(model).resolve(), [], 0
    for f in sorted(glob.glob(SPECS)):
        spec = json.loads(Path(f).read_text())
        for it in spec.get("items") or []:
            seen += 1
            root = Path(it["root"]).resolve()
            files = it.get("files")
            if files:  # an item of single files under root
                bad = [x for x in files if inside((root / x).resolve(), target) or inside(target, (root / x).resolve())]
                if bad:
                    hits.append(f"{Path(f).name} {it['id']} ({it.get('kind')}): files {bad}")
                continue
            if inside(root, target) and root != target:  # the item is a folder inside the weight folder
                hits.append(f"{Path(f).name} {it['id']} ({it.get('kind')}): root {root} is inside it")
            elif inside(target, root):
                rel = str(target.relative_to(root)) + "/" if target != root else ""
                if not rel or not any(re.search(rx, rel) for rx in it.get("exclude") or []):
                    hits.append(f"{Path(f).name} {it['id']} ({it.get('kind')}): root {root} covers it")
    return [f"{name}: offload item covers the weight folder: {h}" for h in hits], seen


def main() -> int:
    plan_path = Path(sys.argv[1])
    no_pool = "--no-pool" in sys.argv[2:]
    restart = "--restart" in sys.argv[2:]  # restart: the chain folder and done results exist by design
    plan = json.loads(plan_path.read_text())
    tr = Path(plan["tr"])
    problems = []
    print("plan", plan_path, "| worktree", WT)
    if tr.exists() and not restart:
        content = sorted(x.name for x in tr.iterdir())
        same = content == ["plan.json"] and (tr / "plan.json").read_bytes() == plan_path.read_bytes()
        if same:
            print(f"chain folder {tr}: prepared (only plan.json, identical to {plan_path})")
        else:
            problems.append(f"chain folder {tr} holds {content[:6]} (only an identical plan.json is allowed)")
    dry = dict(plan, tr=str(tr / "_dryrun_never_written"))
    chain = T.Chain(dry, sleep=lambda s: None)
    chain.save = lambda: None
    chain.mark = lambda step, **kw: None
    try:
        chain.check_code()
        print("check_code: OK (HEAD", plan["commit"], ")")
    except T.ChainError as exc:
        problems.append(f"check_code: {exc}")
    got = {}
    chain.eval_jobs = lambda step, jobs: got.update(jobs)
    chain.tables = lambda: None
    chain.evaluate()
    listing = None
    if not no_pool:
        listing = job_sco.list_jobs()
        if listing is None:
            problems.append("sco job list unreadable")
        else:
            waiting = job_sco.waiting_by_pool(listing)
            print("waiting jobs by pool now (all users):", waiting)
            if plan.get("pool") == "auto":
                pick = min(job_sco.POOLS, key=lambda p: (waiting[p], list(job_sco.POOLS).index(p)))
                print("plan pool auto -> pick_pool would give", pick)
                job_sco.pick_pool = lambda pools=job_sco.POOLS: pick
    env = chain.job_env()
    prefix = env.get("VAGEN_LITE_JOB_PREFIX") or "interiorgs-v10"
    print("job env:", json.dumps(env))
    print("max_eval_jobs", plan.get("max_eval_jobs"), "| retries", plan.get("retries"), "| pool", plan.get("pool"))
    names, total, lo, hi = [], 0, 0.0, 0.0
    for name, (eval_dir, result, model, prompt_format, options, *mode) in got.items():
        args = ([mode[0], str(eval_dir), result, str(model), *options] if mode else
                ["eval", str(eval_dir), result, str(model), prompt_format or "-", *options])
        cards = (int(mode[1]) if len(mode) > 1 else 1) if mode else chain.eval_cards()
        pool = "(skipped)" if no_pool else chain.job_pool(cards=cards)
        sco_name = f"{prefix}-{args[0]}-{name}".replace("_", "-")[-60:]
        names.append(sco_name)
        total += cards
        a, b = EST_H.get(Path(eval_dir).name, (0.0, 0.0))
        if not a:
            problems.append(f"{name}: no time estimate for {Path(eval_dir).name}")
        lo, hi = lo + a * cards, hi + b * cards
        print(f"{name}: {cards} card(s), pool {pool}, sco name {sco_name}, est {a * cards:.2f}-{b * cards:.2f} GPU-h"
              f"\n    args: {' '.join(args)}")
        out = Path(eval_dir) / result
        if not result.startswith("q38"):
            problems.append(f"{name}: result name {result} does not start with q38")
        if tr.resolve() not in out.resolve().parents:
            problems.append(f"{name}: result folder {out} is outside {tr}")
        if out.exists() and not restart:
            problems.append(f"{name}: result folder {out} exists already")
    seen_items = 0
    for m, spec in (plan.get("eval") or {}).get("models", {}).items():
        wp = weight_problems(m, spec["model"])
        op, seen_items = offload_problems(m, spec["model"])
        problems += wp + op
        print(f"weights {m}: {'OK' if not wp else 'PROBLEM'}; offload specs: {'not covered' if not op else 'COVERED'}"
              f"  {spec['model']}")
    print(f"offload specs read: {len(glob.glob(SPECS))} files, {seen_items} items")
    if listing is not None:
        live = [(j.get("display_name"), j.get("state")) for j in listing
                if str(j.get("display_name")) in names and str(j.get("state")) not in job_sco.FINISHED]
        any_prefix = [(j.get("display_name"), j.get("state")) for j in listing
                      if str(j.get("display_name") or "").startswith(prefix + "-")]
        print(f"sco jobs named {prefix}-* (any state):", any_prefix or "none")
        if live:
            problems.append(f"unfinished sco jobs with these names: {live}")
    print(f"{len(got)} jobs; {total} cards if all run at once; estimate {lo:.1f}-{hi:.1f} GPU-h "
          f"(up to {2 * hi:.1f} if every job needed its one retry)")
    for p in problems:
        print("PROBLEM", p)
    print("DRY RUN OK" if not problems else "DRY RUN NOT OK")
    return 0 if not problems else 1


if __name__ == "__main__":
    raise SystemExit(main())
