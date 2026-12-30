"""Runs the training chain's jobs on this machine instead of submitting them to the old cluster's job service (sco).

The chain (data_gen/interiorgs_v10/train_chain.py) reaches its jobs only through functions of job_sco.  patch() replaces
the ones that call sco; job_sco.prepare (which writes the launch script) and job_sco.status stay as they are, and no
tracked file changes, so the plan's commit check still holds.

How a job runs here
  submit()    writes the usual receipt (job/submission.json) and queues the job in $VAGEN_LOCAL_JOBS
  tick()      (called on every poll) records ended jobs and starts queued ones whose cards are free, in the order they
              came: an 8-card job at the head of the queue is waited for, nothing overtakes it but a render service
  the script  examples/train/active_spatial/sco_interiorgs_v10_train.sh hard-codes the card numbers of a machine of its
              own (0 for the render service, 1.. for vLLM, 0-7 for a trainer).  A copy with this job's cards is written to
              job/script_local.sh; the number of places changed is checked, so a changed script is refused, not run wrong
  ports       each job's render service listens on VAGEN_LOCAL_PORT + its first card

Settings (environment)
  VAGEN_LOCAL_JOBS            folder for the queue's records (required)
  VAGEN_LOCAL_GPUS            the cards the queue may use, e.g. 0,1,2,3,4,5,6,7 (required)
  VAGEN_LOCAL_RENDERER_CARD   card of the RL render services, outside the queue's count (it may be one of the cards
                              above, then it is shared with whatever runs there)
  VAGEN_LOCAL_PORT            default 8915

RL needs eight cards for the trainer and one for its render service.  With eight cards only, give
VAGEN_LOCAL_RENDERER_CARD, or start the service on another machine and write its address in
RUN/renderer_external.json {"endpoint": "http://HOST:PORT/render"}.

Tested with stand-in jobs only (migration/local/test_local_jobs.py); never with a real training job.

    python migration/local/local_jobs.py list            # the queue
    python migration/local/local_jobs.py stop JOB_ID     # stop one job
"""
import contextlib
import datetime
import fcntl
import json
import os
import random
import re
import signal
import string
import subprocess
import sys
import time
from pathlib import Path

LIVE = ("STARTING", "RUNNING")
# what a job gets of the chain's environment (the chain itself runs with no cards and its own PYTHONPATH)
KEEP_ENV = ("HOME", "USER", "LOGNAME", "SHELL", "LANG", "LC_ALL", "TMPDIR", "LD_LIBRARY_PATH", "HF_HOME",
            "RENDER_ENV_ROOT", "TRAIN_CC", "TRAIN_CXX", "TRAIN_CUDA_HOME", "Q38_CUDA_COMPAT", "Q38_CUDA_COMPAT_DIR",
            "RAY_START_TRIES", "PATH")


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def state_dir():
    d = Path(os.environ["VAGEN_LOCAL_JOBS"])
    d.mkdir(parents=True, exist_ok=True)
    return d


def cards_all():
    return [int(c) for c in os.environ["VAGEN_LOCAL_GPUS"].split(",") if c.strip()]


def renderer_card():
    c = os.environ.get("VAGEN_LOCAL_RENDERER_CARD", "").strip()
    return int(c) if c else None


@contextlib.contextmanager
def locked():
    with open(state_dir() / "lock", "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def read(job_id):
    p = state_dir() / f"{job_id}.json"
    return json.loads(p.read_text()) if p.is_file() else None


def write(job):
    p = state_dir() / f"{job['job_id']}.json"
    t = p.with_suffix(".tmp")
    t.write_text(json.dumps(job, indent=1))
    t.replace(p)


def all_jobs():
    return sorted((json.loads(p.read_text()) for p in state_dir().glob("pt-*.json")), key=lambda j: j["seq"])


def alive(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return False


def swap(text, pattern, new, count):
    out, n = re.subn(pattern, lambda m: new, text, flags=re.M)
    if n != count:
        raise RuntimeError(f"job script changed: {n} places match {pattern!r}, expected {count}; check local_jobs.script_for")
    return out


def script_for(text, cards):
    """The job script with this job's cards in place of the hard-coded ones."""
    first, rest = cards[0], cards[1:] or cards[:1]
    text = swap(text, r"export CUDA_VISIBLE_DEVICES=0(?=\s)", f"export CUDA_VISIBLE_DEVICES={first}", 5)  # before the lists: a one-card list on card 0 looks the same
    text = swap(text, r"export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7$", "export CUDA_VISIBLE_DEVICES=" + ",".join(map(str, cards)), 2)
    text = swap(text, r"^    start_renderer 0$", f"    start_renderer {first}", 3)
    return swap(text, r"if \(\( n == 1 \)\); then echo 0; else seq -s, 1 \$\(\( n - 1 \)\); fi", "echo " + ",".join(map(str, rest)), 1)


def start(job, cards):
    folder = Path(job["folder"])
    launch = (folder / "launch.sh").read_text()
    script = job["script"]
    if launch.count(f"bash {script} ") != 1:
        raise RuntimeError(f"{folder}/launch.sh does not start {script}")
    (folder / "script_local.sh").write_text(script_for(Path(script).read_text(), cards))
    (folder / "launch_local.sh").write_text(launch.replace(f"bash {script} ", f"bash {folder}/script_local.sh ", 1))
    code = folder / "exit_code"
    code.unlink(missing_ok=True)
    env = {k: os.environ[k] for k in KEEP_ENV if os.environ.get(k)}
    env.update(RENDERER_PORT=str(int(os.environ.get("VAGEN_LOCAL_PORT") or 8915) + cards[0]), RENDERER_GPU=str(cards[0]))
    with open(folder / "local.log", "ab") as log:
        p = subprocess.Popen(["bash", "-c", 'bash "$1"; echo $? > "$2.tmp"; mv "$2.tmp" "$2"', "local_job",
                              str(folder / "launch_local.sh"), str(code)], stdin=subprocess.DEVNULL, stdout=log,
                             stderr=subprocess.STDOUT, env=env, start_new_session=True, cwd="/")
    job.update(state="RUNNING", start_time=now(), pid=p.pid, cards=cards)
    write(job)


def tick():
    """Call with the lock held."""
    jobs = all_jobs()
    for j in jobs:
        if j["state"] == "RUNNING":
            code = Path(j["folder"]) / "exit_code"
            if not code.exists() and not alive(j["pid"]):
                time.sleep(0.5)  # the exit code may be on its way to a shared disk
            if code.exists():
                rc = int(code.read_text().strip() or 1)
                j.update(state="SUCCEEDED" if rc == 0 else "FAILED", exit_code=rc, end_time=now())
                write(j)
            elif not alive(j["pid"]):
                j.update(state="FAILED", exit_code=None, end_time=now())
                write(j)
    busy = {c for j in jobs if j["state"] == "RUNNING" and not j.get("outside") for c in j["cards"]}
    blocked = False
    for j in jobs:
        if j["state"] != "STARTING":
            continue
        if j["mode"] == "renderer" and renderer_card() is not None:
            j["outside"] = True
            start(j, [renderer_card()])
            continue
        free = [c for c in cards_all() if c not in busy]
        if (blocked and j["mode"] != "renderer") or len(free) < j["gpus"]:
            blocked = True
            continue
        start(j, free[:j["gpus"]])
        busy.update(j["cards"])


def stop(job_id):
    """Ends a job's whole process group: SIGTERM, 30 s, SIGKILL.  True once nothing of it is left."""
    with locked():
        j = read(job_id)
        if j is None or j["state"] not in LIVE:
            return True
        if j["state"] == "STARTING":
            j.update(state="STOPPED", end_time=now())
            write(j)
            return True
    for sig, wait in ((signal.SIGTERM, 30), (signal.SIGKILL, 10)):
        try:
            os.killpg(j["pid"], sig)
        except ProcessLookupError:
            break
        end = time.time() + wait
        while time.time() < end and group_alive(j["pid"]):
            time.sleep(0.5)
        if not group_alive(j["pid"]):
            break
    gone = not group_alive(j["pid"])
    with locked():
        j.update(state="STOPPED" if gone else "RUNNING", end_time=now() if gone else None)
        write(j)
    return gone


def group_alive(pgid):
    for p in os.listdir("/proc"):
        if p.isdigit():
            try:
                f = Path(f"/proc/{p}/stat").read_text().rsplit(")", 1)[1].split()
            except (OSError, IndexError):
                continue
            if int(f[2]) == pgid and f[0] != "Z":
                return True
    return False


def patch():
    from data_gen.interiorgs_v10 import job_sco

    cards_all(), state_dir()  # a missing setting ends here, not in the middle of a chain

    def submit(run, job_dir="job"):
        folder = Path(run) / job_dir
        receipt = folder / "submission.json"
        if receipt.exists():
            return json.loads(receipt.read_text())["job_id"]
        prepared = json.loads((folder / "prepared.json").read_text())
        mode, gpus = prepared["mode_args"][0], int(prepared["gpus"])
        if gpus > len(cards_all()) and not (mode == "renderer" and renderer_card() is not None):
            raise SystemExit(f"{folder}: the job takes {gpus} cards, VAGEN_LOCAL_GPUS has {len(cards_all())}")
        if mode == "rl" and renderer_card() is None and len(cards_all()) < 9 and not (Path(run) / "renderer_external.json").is_file():
            raise SystemExit("RL takes 8 cards and its render service one more: set VAGEN_LOCAL_RENDERER_CARD, or start the "
                             f"service elsewhere and write {run}/renderer_external.json (see local_jobs.py)")
        job_id = "pt-local" + "".join(random.choices(string.ascii_lowercase + string.digits, k=8))
        prefix = os.environ.get("VAGEN_LITE_JOB_PREFIX") or "interiorgs-v10"
        with locked():
            seq = max([j["seq"] for j in all_jobs()], default=0) + 1
            write({"job_id": job_id, "seq": seq, "name": f"{prefix}-{mode}-{Path(run).name}".replace("_", "-")[-60:],
                   "mode": mode, "gpus": gpus, "folder": str(folder), "script": f"{job_sco.WORKTREE}/{job_sco.SCRIPT}",
                   "state": "STARTING", "create_time": now(), "start_time": None})
            receipt.write_text(json.dumps({"utc": now(), "job_id": job_id, "command": ["local"]}, indent=1))
            tick()
        return job_id

    def describe(job_id):
        with locked():
            tick()
            j = read(job_id)
        return j if j else {"state": "NOT_FOUND"}

    def delete(run, job_dir="job"):
        receipt = Path(run) / job_dir / "submission.json"
        job_id = json.loads(receipt.read_text())["job_id"]
        state = describe(job_id).get("state")
        rc = 0 if stop(job_id) else 1
        if rc == 0:
            receipt.rename(receipt.with_name(f"submission_{job_id}_deleted.json"))
        return {"job_id": job_id, "state_before": state, "delete_rc": rc}

    job_sco.submit, job_sco.describe, job_sco.delete = submit, describe, delete
    job_sco.pick_pool = lambda pools=job_sco.POOLS: pools[0]
    job_sco.job_hosts = lambda job_id: [(len((read(job_id) or {}).get("cards") or []), "127.0.0.1")] if (read(job_id) or {}).get("cards") else []
    job_sco.pool_view = lambda pool: None  # "not known": the chain then moves no render service
    job_sco.list_jobs = lambda max_pages=100: None
    job_sco.SCO = "/nonexistent/sco"  # anything still calling sco fails at once
    assert job_sco.status.__globals__["describe"] is describe
    return job_sco


def main():
    if sys.argv[1:2] == ["list"]:
        with locked():
            tick()
            for j in all_jobs():
                print(j["job_id"], j["state"], f"cards {j.get('cards') or '-'} of {j['gpus']}", j["name"], j["create_time"][:19], sep="  ")
        return 0
    if len(sys.argv) == 3 and sys.argv[1] == "stop":
        print("stopped" if stop(sys.argv[2]) else "still running")
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
