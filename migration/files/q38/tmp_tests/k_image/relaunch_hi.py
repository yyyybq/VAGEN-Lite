"""Relaunch a train_chain plan with the container image swapped in memory (user 2026-11-28: 不改代码、启动时换镜像).

wc-dev:260617 is gone from the registry (manifest 404); its jobs never start.  The chains' job_sco reads the module
constant IMAGE at submit time only, so this sets job_sco.IMAGE to the new tag before train_chain runs.  No tracked
file changes: HEAD, the plan commit and check_code stay as they are.

Usage (cwd = the chain's tree, the original launch's env; the tree's python):
    python /mnt/umm/users/yinbaiqiao/q38/tmp_tests/k_image/relaunch.py --check run --plan PLAN   # imports and checks only
    python /mnt/umm/users/yinbaiqiao/q38/tmp_tests/k_image/relaunch.py run --plan PLAN
Refuses when another process already runs train_chain with the same plan.
"""
import os
import sys
from datetime import datetime, timezone

OLD = "registry.cn-fz-01.fjscms.com/ccr_fj2/wc-dev:260617"
NEW = "registry.cn-fz-01.fjscms.com/ccr_fj2/wc-dev:cci-20261125070041"


def others_with(plan):
    me = os.getpid()
    hits = []
    for p in os.listdir("/proc"):
        if not p.isdigit() or int(p) == me:
            continue
        try:
            args = open(f"/proc/{p}/cmdline", "rb").read().split(b"\0")
        except OSError:
            continue
        args = [a.decode("utf-8", "replace") for a in args if a]
        if any("train_chain" in a or "relaunch" in os.path.basename(a) for a in args) and plan in args:
            hits.append(f"{p}: {' '.join(args)}")
    return hits


def main():
    argv = sys.argv[1:]
    check = argv[:1] == ["--check"]
    if check:
        argv = argv[1:]
    if len(argv) != 3 or argv[0] != "run" or argv[1] != "--plan":
        print("usage: relaunch.py [--check] run --plan PLAN", file=sys.stderr)
        return 2
    plan = argv[2]
    wt = os.environ.get("VAGEN_LITE_WORKTREE", "")
    probs = []
    if not wt or os.path.realpath(os.getcwd()) != os.path.realpath(wt):
        probs.append(f"cwd {os.getcwd()} is not VAGEN_LITE_WORKTREE {wt!r}")
    if os.environ.get("VAGEN_LITE_JOB_PRIORITY") != "HIGH":
        probs.append("VAGEN_LITE_JOB_PRIORITY is not HIGH")
    if not os.path.isfile(plan):
        probs.append(f"no plan {plan}")
    hits = others_with(plan)
    if hits:
        probs.append("another chain runs this plan: " + " | ".join(hits))
    from data_gen.interiorgs_v10 import job_sco, train_chain
    if not os.path.realpath(job_sco.__file__).startswith(os.path.realpath(wt) + "/"):
        probs.append(f"job_sco {job_sco.__file__} is not in {wt}")
    if job_sco.IMAGE != OLD:
        probs.append(f"job_sco.IMAGE is {job_sco.IMAGE}, not {OLD}")
    for p in probs:
        print("REFUSE", p, flush=True)
    if probs:
        return 1
    job_sco.IMAGE = NEW
    from data_gen.interiorgs_v10 import job_sco as again
    utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(f"# {utc} relaunch.py pid {os.getpid()}: job_sco.IMAGE {OLD} -> {again.IMAGE} "
          f"(priority HIGH, user 2026-11-28 改high重提; user 2026-11-28 不改代码、启动时换镜像; the 260617 jobs of this chain were deleted first); plan {plan}",
          flush=True)
    if check:
        print("check only: not running", flush=True)
        return 0
    return train_chain.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
