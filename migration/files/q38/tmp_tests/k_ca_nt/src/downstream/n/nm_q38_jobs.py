#!/usr/bin/env python3
"""q38 near transfer (RoboCasa365, frozen weights; q38 k_nt copy, 2026-11-27): builds the one-card job of a q38 start
of nm_starts.json, PREPARE ONLY.  The user's decision (planning doc v3 section 8 item 6): the downstream env serves
qwen3_5, the processor comes from the model's folder (an error if it has none), thinking off is an eval setting, the
weights are C0 e5 + the 4 main RL picks + step 300; "先把环境修好、干跑通过，平台恢复后再交" -- so this tool never
submits.  A person submits a prepared job later with  python downstream/sco_job.py submit --run RUN.

    python downstream/n/nm_q38_jobs.py --names Q38-C0e5 [...] --version nohist|hist|both --jobs DIR \
        --nm-out NM --n3-out N3 [--pool h800]

Per start: DIR/<name>_<version>/run_q38nt.sh (the payload), eval_settings.json (the eval settings and the code
state: the source commit and the diffs' sha256 of k_nt), and job/ (sco_job.prepare: launch.sh, prepared.json; pool
h800, one card, as the container's root like the 8B Qwen3 starts).  The versions are the 8B ones:
  nohist  run_nm.sh NM/<name> on N1's merged 600 instances, 12 episodes at once, corrupted ones again at 4;
  hist    run_n3.sh tier gd (history) into N3/gd/<name>, "gd:12 gd:4", N3_DROP_CORRUPTED=1;
  both    nohist then hist in one job (as GC0-SFT's run_3b.sh).
Settings in every payload: N_VLM_PY = downstream/n/q38_vlm_py.sh (the q38 env's Python with the CUDA compat libs and
CC / CXX), N_ENABLE_THINKING=0, N_RENDER_FIX=0 (the 8B reference rows' render), N_VAL_ENV = the start's own val_env,
OWNER_UID / OWNER_GID 10174 (the account's uid since 2026-11-25; the scripts' default 20325 is the old one).
Refuses a start that is not a q38 one (base Q38B), a missing val_env, or an output folder that exists.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import shlex
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import nm_starts  # noqa: E402

N = Path("/mnt/umm/users/yinbaiqiao/downstream_runs/n")
INSTANCES = N / "n2_20261103/instances_600.jsonl"  # N1's merged 600 (read only)
C_INSTANCES = N / "n3_20261103/recheck_sphere_v2/solvable.jsonl"  # run_n3.sh's positional args (tier gd reads neither)
E_INSTANCES = N / "n3_20261103/e_gen/instances_final.jsonl"
VERSIONS = ("nohist", "hist", "both")
OWNER = "10174"
SETTINGS = {"enable_thinking": False, "N_ENABLE_THINKING": "0", "N_RENDER_FIX": "0", "decoding": "greedy",
            "max_turns_and_steps": "from val_env", "workers": "12, corrupted again at 4", "gpus": 1}


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_state() -> dict:
    """The copy's source commit and its diffs (k_nt/SOURCE_COMMIT, k_nt/diffs/*.diff), the copy having no git."""
    k = WT.parent
    commit = (k / "SOURCE_COMMIT").read_text().strip() if (k / "SOURCE_COMMIT").is_file() else None
    diffs = {p.name: sha256(p) for p in sorted((k / "diffs").glob("*.diff"))} if (k / "diffs").is_dir() else {}
    return {"source": "VAGEN-Lite-downstream git archive (downstream/)", "commit": commit, "copy": str(WT),
            "diffs_sha256": diffs}


def payload_script(e: dict, version: str, nm_out: Path, n3_out: Path, pool: str) -> str:
    q = shlex.quote
    name, ve = e["name"], e["val_env"]
    hist = {"nohist": "no", "hist": "yes", "both": "no, then yes"}[version]
    lines = [
        "#!/usr/bin/env bash",
        f"# q38 near transfer, start {name} ({e['path']}), version {version}; built by nm_q38_jobs.py "
        f"{datetime.datetime.now(datetime.timezone.utc):%Y-%m-%dT%H:%M:%SZ}.",
        "set -uo pipefail",
        f"WT={q(str(WT))}",
        "export N_VLM_PY=\"$WT/downstream/n/q38_vlm_py.sh\" N_ENABLE_THINKING=0 N_RENDER_FIX=0 "
        f"OWNER_UID={OWNER} OWNER_GID={OWNER}",
        f"echo \"[q38nt] eval settings: start={name} history={hist} enable_thinking=False (N_ENABLE_THINKING=0) "
        f"render_fix=0 val_env={ve} instances={INSTANCES} pool={pool} N_VLM_PY=$N_VLM_PY $(date -u +%FT%TZ)\"",
        "rc1=0 rc2=0",
    ]
    if version in ("nohist", "both"):
        lines.append(f"bash \"$WT/downstream/n/run_nm.sh\" {q(str(nm_out / name))} {q(str(INSTANCES))} {q(name)} 12 4; "
                     "rc1=$?")
    if version in ("hist", "both"):
        lines.append(f"env N3_DROP_CORRUPTED=1 N_VAL_ENV={q(ve)} D_INSTANCES={q(str(INSTANCES))} "
                     f"bash \"$WT/downstream/n/run_n3.sh\" {q(str(n3_out))} {q(name)} {q(str(C_INSTANCES))} "
                     f"{q(str(E_INSTANCES))} 'gd:12 gd:4' 12; rc2=$?")
    lines += [f"echo \"[q38nt] {name} rc_nohist=$rc1 rc_hist=$rc2 $(date -u +%FT%TZ)\"", "exit $(( rc1 || rc2 ))", ""]
    return "\n".join(lines)


def job_name(name: str, version: str) -> str:
    return "nt-" + nm_starts.job_name(name)[3:] + "-" + version


def prepare(names, version: str, jobs: Path, nm_out: Path, n3_out: Path, pool: str = "h800",
            starts_file: Path = nm_starts.STARTS) -> list:
    import sco_job

    if version not in VERSIONS:
        raise ValueError(f"version must be one of {VERSIONS}")
    if pool not in sco_job.POOLS:
        raise ValueError(f"pool must be one of {sco_job.POOLS}")
    by = nm_starts.by_name(nm_starts.load(starts_file))
    problems = nm_starts.check([by[n] for n in names if n in by])
    missing = [n for n in names if n not in by]
    if missing or problems:
        raise ValueError(f"not in {starts_file}: {missing}; check: {problems}")
    for f in (INSTANCES, C_INSTANCES, E_INSTANCES):
        if not f.is_file():
            raise FileNotFoundError(f)
    rows = []
    for n in names:
        e = by[n]
        if e.get("base") != "Q38B":
            raise ValueError(f"{n} is not a q38 start (base {e.get('base')})")
        outs = ([nm_out / n] if version != "hist" else []) + ([n3_out / "gd" / n] if version != "nohist" else [])
        if any(o.exists() for o in outs):
            raise FileExistsError(f"{n}: an output folder exists: {[str(o) for o in outs if o.exists()]}")
        run = Path(jobs) / f"{n}_{version}"
        if (run / "job/submission.json").exists():
            raise FileExistsError(f"{run} was already submitted")
        run.mkdir(parents=True, exist_ok=True)
        script = run / "run_q38nt.sh"
        script.write_text(payload_script(e, version, Path(nm_out), Path(n3_out), pool))
        script.chmod(0o755)
        rec = {"start": n, "weights": e["path"], "val_env": e["val_env"], "version": version,
               "history": {"nohist": [False], "hist": [True], "both": [False, True]}[version],
               "pool": pool, "instances": str(INSTANCES), "outputs": [str(o) for o in outs],
               "settings": SETTINGS, "code": code_state(), "submitted": False,
               "submit_later_with": f"python {WT}/downstream/sco_job.py submit --run {run}"}
        (run / "eval_settings.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False) + "\n")
        launch = sco_job.prepare(run, 1, pool, job_name(n, version), ["bash", str(script)], as_root=True)
        rows.append({"name": n, "run": str(run), "launch": str(launch), "job_name": job_name(n, version)})
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--version", choices=VERSIONS, required=True)
    ap.add_argument("--jobs", type=Path, required=True)
    ap.add_argument("--nm-out", type=Path, required=True, help="the no-history outputs' root (NM/<name>)")
    ap.add_argument("--n3-out", type=Path, required=True, help="the history outputs' root (N3/gd/<name>)")
    ap.add_argument("--pool", default="h800")
    ap.add_argument("--starts", type=Path, default=nm_starts.STARTS)
    args = ap.parse_args(argv)
    rows = prepare(args.names, args.version, args.jobs, args.nm_out, args.n3_out, args.pool, args.starts)
    print(json.dumps(rows, indent=1, ensure_ascii=False))
    print("prepared only; nothing submitted")
    return 0


if __name__ == "__main__":
    sys.exit(main())
