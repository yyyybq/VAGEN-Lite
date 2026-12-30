"""k_tce1s2_nt copy of k_r12_nt/tests/check_guarded.py (2026-12-27; only the module name differs): runs
submit_hi_tce1s2.py in --check mode (it prints each prepared run's create-command flags and its refusal checks; it
submits nothing) under a guard: the only sco call let through is the read-only `sco acp jobs list` (the live-job
check); any other sco call (create, stop, delete, ...) raises, and sco_job.submit raises.  Nothing of sco's output is
printed here (submit_hi_tce1s2 prints only the number of jobs listed).
Usage: <vagen-lite python> -I -B check_guarded.py RUN [RUN ...]"""
import subprocess
import sys
from pathlib import Path

K = Path(__file__).resolve().parents[1]
real_run, real_popen = subprocess.run, subprocess.Popen
counts = {"sco acp jobs list": 0, "other": 0}


def guard(argv):
    a = [str(x) for x in argv] if isinstance(argv, (list, tuple)) else str(argv).split()
    text = " ".join(a)
    if a and (a[0].endswith("sco") or "/.sco/" in a[0] or "sco" in text.split("/")[-1].split()):
        if a[1:4] != ["acp", "jobs", "list"]:
            raise RuntimeError(f"k_tce1s2_nt check: sco call refused: {text[:200]}")
        counts["sco acp jobs list"] += 1
    else:
        counts["other"] += 1
        raise RuntimeError(f"k_tce1s2_nt check: unexpected subprocess refused: {text[:200]}")


def run(argv, *a, **k):
    guard(argv)
    return real_run(argv, *a, **k)


class Popen(real_popen):
    def __init__(self, argv, *a, **k):
        guard(argv)
        super().__init__(argv, *a, **k)


subprocess.run, subprocess.Popen = run, Popen
sys.path.insert(0, str(K))
import submit_hi_tce1s2  # noqa: E402


def no_submit(*a, **k):
    raise RuntimeError("k_tce1s2_nt check: sco_job.submit refused")


submit_hi_tce1s2.sco_job.submit = no_submit
sys.argv = [str(K / "submit_hi_tce1s2.py"), "--check", *sys.argv[1:]]
rc = submit_hi_tce1s2.main()
print("subprocess calls made:", counts)
sys.exit(rc)
