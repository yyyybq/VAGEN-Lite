"""Submit one prepared near-transfer job of the continuous-action weights (nt_weight.sh): k_tce1s2_nt/submit_hi_tce1s2.py
with the copy, the spec and the registration mark changed (nt_submit_make.sh); image swapped in memory, priority HIGH.

    python -I -B nt_submit.py NAME --check RUN | nt_submit.py NAME RUN
"""
import json
import sys
from pathlib import Path

if len(sys.argv) < 2 or not sys.argv[1].startswith("Q38CA"):
    raise SystemExit("usage: nt_submit.py NAME [--check] RUN   (NAME: the folder of k_ca_nt_runs)")
K = Path("/mnt/umm/users/yinbaiqiao/q38/tmp_tests/k_ca_nt_runs") / sys.argv.pop(1)
T = Path("/mnt/umm/users/yinbaiqiao/q38/tmp_tests")
sys.path.insert(0, str(K / "src/downstream"))
import sco_job  # noqa: E402

OLD = "registry.cn-fz-01.fjscms.com/ccr_fj2/wc-dev:260617"
NEW = "registry.cn-fz-01.fjscms.com/ccr_fj2/wc-dev:cci-20261125070041"
JOBS = (Path("/mnt/umm/users/yinbaiqiao/q38/runs/q38-nt/jobs"),)
NAMES = [e["name"] for e in json.loads((K / "spec.json").read_text())]
MARKS = [("k_ca_run/prereg_pushed.txt", "e3b5ee1987dba3d3af0edd5aea81216e3c152e3b", "v2.6")]  # (mark file under tmp_tests, commit, version)


def patched():
    if sco_job.IMAGE != OLD:
        raise SystemExit(f"REFUSE sco_job.IMAGE is {sco_job.IMAGE}, not {OLD}")
    if Path(sco_job.__file__).resolve() != (K / "src/downstream/sco_job.py").resolve():
        raise SystemExit(f"REFUSE sco_job is {sco_job.__file__}")
    sco_job.IMAGE = NEW
    orig = sco_job.create_command

    def create_command(job, prepared):
        c = orig(job, prepared)
        if c.count("--priority=NORMAL") != 1 or c.count(f"--container-image-url={NEW}") != 1:
            raise SystemExit(f"REFUSE unexpected create command: {[x for x in c if x.startswith('--')]}")
        return ["--priority=HIGH" if x == "--priority=NORMAL" else x for x in c]

    sco_job.create_command = create_command


def order_problems() -> list:
    """The registration is on GitHub: every push mark names its commit."""
    p = []
    for rel, commit, ver in MARKS:
        try:
            mark = (T / rel).read_text()
        except OSError:
            mark = ""
        if commit not in mark:
            p.append(f"PREREG {ver} push mark absent ({rel})")
    return p


def problems(run: Path, jobs) -> list:
    p = []
    job = run / "job"
    if run.parent.resolve() not in [j.resolve() for j in JOBS]:
        p.append(f"{run} is not under {JOBS}")
        return p
    if run.name not in {f"{n}_both" for n in NAMES}:
        p.append(f"{run.name} is not one of this batch's 1 run(s)")
        return p
    for f in ("prepared.json", "launch.sh"):
        if not (job / f).is_file():
            p.append(f"no {job / f}")
    if not (run / "eval_settings.json").is_file() or not (run / "run_q38nt.sh").is_file():
        p.append("no eval_settings.json / run_q38nt.sh")
    if p:
        return p
    if (job / "submission.json").exists():
        p.append("a live receipt exists")
    if (job / sco_job.UNCERTAIN).exists():
        p.append("an uncertain mark exists")
    if (job / "exit_code").exists() or (job / "worker.log").exists():
        p.append("worker.log / exit_code exist: the run has run before")
    rec = json.loads((run / "eval_settings.json").read_text())
    prep = json.loads((job / "prepared.json").read_text())
    for o in rec.get("outputs") or []:
        if Path(o).exists():
            p.append(f"output exists: {o}")
    w = Path(rec.get("weights") or "/nonexistent")
    if not (w / "config.json").is_file() or not list(w.glob("*.safetensors")):
        p.append(f"weights folder incomplete: {w}")
    else:  # every shard the index names is there and not empty; a checkpoint of a run has its COMPLETE marker
        idx = w / "model.safetensors.index.json"
        try:
            shards = sorted(set(json.loads(idx.read_text())["weight_map"].values())) if idx.is_file() else ["model.safetensors"]
        except (OSError, ValueError, KeyError) as e:
            shards = []
            p.append(f"weights index unreadable: {idx} ({e})")
        bad = [s for s in shards if not ((w / s).is_file() and (w / s).stat().st_size > 0)]
        if bad:
            p.append(f"weights folder {w}: missing or empty shards {bad}")
        if "/global_step_" in str(w) and not (Path(str(w).split("/actor/huggingface")[0]) / "COMPLETE").exists():
            p.append(f"no COMPLETE for {w}")
        for f in ("tokenizer_config.json", "chat_template.jinja", "tokenizer.json"):
            if not (w / f).is_file():
                p.append(f"weights folder {w}: no {f}")
    if not Path(rec.get("val_env") or "/nonexistent").is_file():
        p.append(f"no val_env {rec.get('val_env')}")
    if prep.get("pool") != "h800" or prep.get("gpus") != 1 or prep.get("worktree") != str(K / "src"):
        p.append(f"prepared.json not as expected: {prep}")
    if rec.get("code", {}).get("copy") != str(K / "src"):
        p.append("eval_settings.json code.copy differs")
    name = f"downstream-{prep.get('name')}"
    if jobs is None:
        p.append("job list unreadable")
    else:
        live = [(j.get("name"), j.get("state")) for j in jobs
                if j.get("display_name") == name and str(j.get("state")) not in sco_job.FINISHED]
        if live:
            p.append(f"live job(s) named {name}: {live}")
    return p


def main():
    argv = sys.argv[1:]
    check = argv[:1] == ["--check"]
    runs = [Path(a) for a in (argv[1:] if check else argv)]
    if not runs:
        print(__doc__)
        return 2
    patched()
    op = order_problems()
    if op:
        print(("NOTE (check only) " if check else "REFUSE ") + "; ".join(op), flush=True)
        if not check:
            return 1
    jobs = sco_job.list_jobs()
    print(f"jobs listed: {None if jobs is None else len(jobs)}", flush=True)
    for run in runs:
        probs = problems(run, jobs)
        if probs:
            print("REFUSE", run.name, probs, flush=True)
            return 1
        prep = json.loads((run / "job/prepared.json").read_text())
        cmd = sco_job.create_command(run / "job", prep)
        print(run.name, [x for x in cmd if x.startswith(("--aec2-name", "--job-name", "--priority", "--container-image-url",
                                                         "--worker-spec", "--worker-nodes", "--command"))], flush=True)
        if check:
            continue
        jid = sco_job.submit(run)
        print("SUBMITTED", run.name, jid, flush=True)
    print("check only: nothing submitted" if check else "done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
