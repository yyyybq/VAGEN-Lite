"""Starts (or goes on with) one training chain on this machine: train_chain with local_jobs in place of sco.

    cd RUN_FOLDER && python -B ROOT/VAGEN-Lite/migration/local/relaunch_local.py [--check] run --plan PLAN
                                                                              (start_local.sh does this)

Refuses when the folder is not VAGEN_LITE_WORKTREE or another process runs the same plan.
"""
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import local_jobs  # noqa: E402


def others_with(plan):
    hits = []
    for p in os.listdir("/proc"):
        if not p.isdigit() or int(p) == os.getpid():
            continue
        try:
            args = [a.decode("utf-8", "replace") for a in open(f"/proc/{p}/cmdline", "rb").read().split(b"\0") if a]
        except OSError:
            continue
        if any("train_chain" in a or "relaunch" in os.path.basename(a) for a in args[:6]) and plan in args:
            hits.append(p)
    return hits


def main():
    argv = sys.argv[1:]
    check = argv[:1] == ["--check"]
    argv = argv[1:] if check else argv
    if len(argv) != 3 or argv[0] != "run" or argv[1] != "--plan":
        print(__doc__, file=sys.stderr)
        return 2
    wt, plan = os.environ.get("VAGEN_LITE_WORKTREE", ""), argv[2]
    probs = []
    if not wt or os.path.realpath(os.getcwd()) != os.path.realpath(wt):
        probs.append(f"cwd {os.getcwd()} is not VAGEN_LITE_WORKTREE {wt!r}")
    if not os.path.isfile(plan):
        probs.append(f"no plan {plan}")
    if others_with(plan):
        probs.append(f"another process runs this plan: {others_with(plan)}")
    for p in probs:
        print("REFUSE", p, flush=True)
    if probs:
        return 1
    from data_gen.interiorgs_v10 import train_chain
    job_sco = local_jobs.patch()
    local_jobs.script_for(open(f"{job_sco.WORKTREE}/{job_sco.SCRIPT}").read(), [0, 1])  # the script is the one known here
    print(f"# {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} relaunch_local pid {os.getpid()}: jobs run here on cards "
          f"{os.environ['VAGEN_LOCAL_GPUS']}; plan {plan}", flush=True)
    if check:
        print("check only: not running", flush=True)
        return 0
    return train_chain.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
