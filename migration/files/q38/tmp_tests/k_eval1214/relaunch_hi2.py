"""relaunch_hi.py plus an in-memory change to how the chain reads a job's state (PROPOSED 2026-12-16; to be used only
after the user approves it: it changes which events the chain counts as a job's end).  v2 after an independent review.

Why: job_sco.describe maps ANY non-zero return of `sco acp jobs describe` to state NOT_FOUND, and train_chain counts
NOT_FOUND as "the job ended" at once (job_gone) and spends a retry; its delete() then describes again and, when the
job is there after all, stops and deletes a good queued job.  On 12-14 20:54Z / 21:44Z and 12-16 22:04Z / 22:08Z this
spent 5 retries of 2-card evals that never ran (the replaced jobs are gone: deleted by the chain itself).
Change (eval_only chains only; not reviewed for RL chains):
  describe(): each failed sco call (rc != 0, bad JSON, OSError) is tried again, 4 tries 15 s apart, every failure
  logged.  NOT_FOUND only when sco says, twice 15 s apart, that THIS job does not exist ("Training job (<id>) does
  not exist", or trainingJobNotFound + status code 404 + the id); if the second call returns JSON, that is used.
  After 4 other failures: state "UNKNOWN" (not finished, not SUSPENDED, not NOT_FOUND): the chain polls again later.
  delete(): job_sco.delete is repeated while its sco delete returns rc != 0 (up to 10 times, 60 s apart), so a sco
  failure there cannot turn a resubmission into a no-op that spends a second retry.  Exceptions propagate as before.
Nothing else changes: same plans, same tree, no tracked file touched (as relaunch_hi.py swaps job_sco.IMAGE in memory).
Usage: exactly as relaunch_hi.py (cwd = the chain's tree, the original launch's env, VAGEN_LITE_JOB_PRIORITY=HIGH):
    python -B relaunch_hi2.py [--check] run --plan PLAN
Scripts that look for chain processes must match "relaunch_hi" (covers relaunch_hi.py and relaunch_hi2.py).
"""
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, "/mnt/umm/users/yinbaiqiao/q38/tmp_tests/k_image")  # relaunch_hi.py lives there
import relaunch_hi  # noqa: E402  (imports nothing from the tree at import time)


def _log(m):
    print(f"# {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} relaunch_hi2: {m}", flush=True)


def patch():
    from data_gen.interiorgs_v10 import job_sco

    sco = job_sco.SCO
    orig_delete = job_sco.delete

    def call(job_id):
        """(json or None, gone?, message)"""
        try:
            res = subprocess.run([sco, "acp", "jobs", "describe", "--workspace-name=aigc", "-o", "json", job_id],
                                 capture_output=True, text=True)
        except OSError as e:
            return None, False, f"OSError {e!r}"
        if res.returncode == 0:
            try:
                return json.loads(res.stdout), False, ""
            except ValueError:
                return None, False, "bad json: " + res.stdout[:200]
        msg = (res.stdout or "") + (res.stderr or "")
        gone = (f"Training job ({job_id}) does not exist" in msg
                or ("trainingJobNotFound" in msg and "status code: 404" in msg and job_id in msg))
        return None, gone, msg

    def describe(job_id: str) -> dict:
        msg = ""
        for i in range(4):
            d, gone, msg = call(job_id)
            if d is not None:
                return d
            if gone:
                time.sleep(15)
                d2, gone2, msg2 = call(job_id)
                if d2 is not None:
                    _log(f"describe {job_id}: a 404 then JSON (used the JSON): {msg.strip()[:300]}")
                    return d2
                if gone2:
                    return {"state": "NOT_FOUND"}
                msg = msg2
            _log(f"describe {job_id} try {i + 1}/4 failed: {msg.strip()[:400]}")
            if i < 3:
                time.sleep(15)
        _log(f"describe {job_id}: 4 failed sco calls, read as UNKNOWN (not as NOT_FOUND)")
        return {"state": "UNKNOWN"}

    def delete(run, job_dir="job"):
        r = None
        for i in range(10):
            r = orig_delete(run, job_dir)
            if r.get("delete_rc") == 0:
                return r
            _log(f"delete {run}/{job_dir} try {i + 1}/10: {r}")
            if i < 9:
                time.sleep(60)
        return r

    describe.__doc__ = "relaunch_hi2: retried; NOT_FOUND only when sco says twice that this job does not exist"
    delete.__doc__ = "relaunch_hi2: job_sco.delete repeated while sco delete fails"
    job_sco.describe = describe
    job_sco.delete = delete
    assert job_sco.status.__globals__["describe"] is describe
    _log("job_sco.describe and job_sco.delete wrapped")


if __name__ == "__main__":
    patch()
    raise SystemExit(relaunch_hi.main())
