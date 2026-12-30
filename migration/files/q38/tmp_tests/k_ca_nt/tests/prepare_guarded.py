"""k_nt: runs nm_q38_jobs.main(ARGS) of a copy with every sco call refused: subprocess.run / Popen of anything naming
sco raise, and sco_job.submit raises.  Usage: <verl python> -I -B prepare_guarded.py SRC_DOWNSTREAM ARGS..."""
import subprocess
import sys
from pathlib import Path

src = Path(sys.argv[1])
sys.path[:0] = [str(src / "n"), str(src)]
real_run, real_popen = subprocess.run, subprocess.Popen
calls = []


def guard(argv):
    text = " ".join(map(str, argv)) if isinstance(argv, (list, tuple)) else str(argv)
    calls.append(text)
    if "sco" in text.split("/")[-1].split() or "/.sco/" in text or text.split()[0].endswith("sco"):
        raise RuntimeError(f"k_nt dry run: sco call refused: {text[:200]}")


def run(argv, *a, **k):
    guard(argv)
    return real_run(argv, *a, **k)


class Popen(real_popen):
    def __init__(self, argv, *a, **k):
        guard(argv)
        super().__init__(argv, *a, **k)


subprocess.run, subprocess.Popen = run, Popen
import sco_job  # noqa: E402


def no_submit(*a, **k):
    raise RuntimeError("k_nt dry run: sco_job.submit refused")


sco_job.submit = no_submit
import nm_q38_jobs  # noqa: E402

rc = nm_q38_jobs.main(sys.argv[2:])
print("subprocess calls made:", calls)
sys.exit(rc)
