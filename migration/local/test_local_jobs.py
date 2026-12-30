"""The local job queue with stand-in jobs (no card, no model): order, card numbers, exit codes, failure, stop, delete,
the external render card and the refusals.  Run in the run folder, about half a minute:

    cd ROOT/VAGEN-Lite-q38-ca && VAGEN_LITE_WORKTREE=$PWD PYTHONPATH=$PWD python -B ROOT/VAGEN-Lite/migration/local/test_local_jobs.py
"""
import os
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import local_jobs  # noqa: E402

FAKE = """#!/bin/bash
# stand-in for the job script: the lines local_jobs.script_for edits, then a record of what this job was given
MODE=$1 RUN=$2
f() {
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export CUDA_VISIBLE_DEVICES=0 a=1
export CUDA_VISIBLE_DEVICES=0 a=1
export CUDA_VISIBLE_DEVICES=0 a=1
export CUDA_VISIBLE_DEVICES=0 a=1
    start_renderer 0
    start_renderer 0
}
start_renderer() { echo "renderer $1" >> "$RUN/cards.txt"; }
main() {
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
echo "all $CUDA_VISIBLE_DEVICES port $RENDERER_PORT" >> "$RUN/cards.txt"
export CUDA_VISIBLE_DEVICES=0 a=1
echo "first $CUDA_VISIBLE_DEVICES" >> "$RUN/cards.txt"
n=2; echo "rest $(if (( n == 1 )); then echo 0; else seq -s, 1 $(( n - 1 )); fi)" >> "$RUN/cards.txt"
    start_renderer 0
}
main
[ -e "$RUN/fail" ] && exit 3
while [ -e "$RUN/hold" ]; do sleep 0.2; done
exit 0
"""


class LocalJobs(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="local_jobs_test."))
        os.environ.update(VAGEN_LOCAL_JOBS=str(self.tmp / "queue"), VAGEN_LOCAL_GPUS="0,1,2,3,4,5,6,7", VAGEN_LOCAL_RENDERER_CARD="",
                          VAGEN_LOCAL_PORT="9000")
        self.job_sco = local_jobs.patch()
        tree = self.tmp / "tree"
        (tree / self.job_sco.SCRIPT).parent.mkdir(parents=True)
        (tree / self.job_sco.SCRIPT).write_text(FAKE)
        self.real, self.job_sco.WORKTREE = self.job_sco.WORKTREE, str(tree)

    def tearDown(self):
        for j in local_jobs.all_jobs():
            local_jobs.stop(j["job_id"])
        self.job_sco.WORKTREE = self.real
        shutil.rmtree(self.tmp)  # this test's own folder

    def run_job(self, name, mode, gpus, *flags):
        run = self.tmp / name
        run.mkdir()
        for f in flags:
            (run / f).touch()
        self.job_sco.prepare(run, gpus, [mode, str(run)])
        self.job_sco.submit(run)
        return run

    def wait(self, run, state, seconds=15):
        end = time.time() + seconds
        while time.time() < end:
            s = self.job_sco.status(run)
            if s["state"] == state:
                return s
            time.sleep(0.2)
        self.fail(f"{run.name}: {self.job_sco.status(run)}, expected {state}")

    def test_real_script_is_the_known_one(self):
        text = Path(self.real, self.job_sco.SCRIPT).read_text()
        out = local_jobs.script_for(text, [5, 6])
        self.assertIn("start_renderer 5", out)
        self.assertNotRegex(out, r"export CUDA_VISIBLE_DEVICES=0\s")
        one = local_jobs.script_for(text, [0])  # the render service on card 0
        self.assertEqual((one.count("start_renderer 0\n"), one.count("CUDA_VISIBLE_DEVICES=0,1,")), (3, 0))
        with self.assertRaises(RuntimeError):
            local_jobs.script_for(text.replace("start_renderer 0", "start_renderer 9", 1), [5, 6])

    def test_queue_cards_and_order(self):
        a = self.run_job("a", "eval", 2, "hold")
        b = self.run_job("b", "eval", 2, "hold")
        big = self.run_job("big", "sft", 8, "hold")
        late = self.run_job("late", "eval", 2)
        self.wait(a, "RUNNING"), self.wait(b, "RUNNING")
        time.sleep(1)
        self.assertEqual(self.job_sco.status(big)["state"], "STARTING")
        self.assertEqual(self.job_sco.status(late)["state"], "STARTING")  # nothing overtakes the 8-card job
        self.assertEqual((b / "cards.txt").read_text().splitlines(), ["all 2,3 port 9002", "first 2", "rest 3", "renderer 2"])
        self.assertEqual(self.job_sco.submit(a), self.job_sco.status(a)["job_id"])  # a second submit starts nothing
        (a / "hold").unlink(), (b / "hold").unlink()
        self.wait(a, "SUCCEEDED"), self.wait(big, "RUNNING")
        (big / "hold").unlink()
        self.assertTrue(self.wait(late, "SUCCEEDED")["finished"])

    def test_failure_stop_delete(self):
        self.wait(self.run_job("bad", "eval", 1, "fail"), "FAILED")
        run = self.run_job("long", "eval", 1, "hold")
        job = self.wait(run, "RUNNING")["job_id"]
        self.assertEqual(self.job_sco.delete(run)["delete_rc"], 0)
        self.assertEqual(local_jobs.read(job)["state"], "STOPPED")
        self.assertFalse(local_jobs.group_alive(local_jobs.read(job)["pid"]))
        self.assertFalse((run / "job/submission.json").exists())

    def test_rl_needs_a_render_card(self):
        with self.assertRaises(SystemExit):
            self.run_job("rl1", "rl", 8)
        os.environ["VAGEN_LOCAL_RENDERER_CARD"] = "7"
        rl = self.run_job("rl2", "rl", 8, "hold")
        r = self.run_job("svc", "renderer", 1, "hold")
        self.wait(rl, "RUNNING"), self.wait(r, "RUNNING")  # the service runs beside the trainer
        self.assertEqual(local_jobs.read(self.job_sco.status(r)["job_id"])["cards"], [7])


if __name__ == "__main__":
    unittest.main(verbosity=2)
