#!/bin/bash
# Start the probe eval-only chain of PREREG_Q38 v2.5 section 4.8.6 (report only).
# A copy of k_r12_qa/launch_r12_qa.sh with the tag's folder, prefix and job count changed and the order gate replaced
# (derived by named replacements; diff in k_tce1s2_qa/logs/launch_from_r12.diff):
#   qa    q38-tce1s2-qa    probe 838 on the third 辛-1ep seed q38tce1s2 at step 150, 1 job(s)
# Plans: k_tce1s2_qa/plans/<tag>/plan.json (make_tce1s2_qa_plan.py), pinned by plans/PLANS.sha256.  Tree
# VAGEN-Lite-q38mx at 066e03ba (qwen38-mx; qa_eval no_stack_dump), as the main line's q38-mainrl-easi.  The chain starts
# through k_eval1214/relaunch_hi2.py (= k_image/relaunch_hi.py: job_sco.IMAGE swapped in memory to
# wc-dev:cci-20261125070041, VAGEN_LITE_JOB_PRIORITY=HIGH; plus the 12-17 user-approved change for eval-only chains: a
# failed sco describe is retried and read as UNKNOWN, NOT_FOUND only when sco says twice that the job does not exist)
# with the env file of the q38-mainrl-easi launch (k_image/env_q38-mainrl-easi_2096244), the way k_image/nodump_qa.sh
# restarted that chain.  Order: only after the registration is on GitHub (the push marks the launchers wrote after they
# read the branch tip).  The plan maker refuses a checkpoint without its COMPLETE marker.  The 12-25 condition "main
# results opened first" does not apply (section 4.7.6: submit once the step-150 checkpoint is complete; the results
# stay unopened until the registered moment).  An eval-only chain writes results only (MBs): the quota row is printed,
# not judged.
#   cd $K; bash launch_tce1s2_qa.sh qa --check     every check + dry run + relaunch_hi2 --check; starts nothing
#   cd $K; setsid nice -n 19 bash launch_tce1s2_qa.sh qa >> logs/launch_qa.log 2>&1 < /dev/null &
set -u
K=/mnt/umm/users/yinbaiqiao/q38/tmp_tests/k_tce1s2_qa
KT=/mnt/umm/users/yinbaiqiao/q38/tmp_tests
KI=/mnt/umm/users/yinbaiqiao/q38/tmp_tests/k_image
RELAUNCH=/mnt/umm/users/yinbaiqiao/q38/tmp_tests/k_eval1214/relaunch_hi2.py
DRY=/mnt/umm/users/yinbaiqiao/q38/tmp_tests/k_qa1127/dryrun_qa1127.py
PY=/mnt/umm/users/yinbaiqiao/.conda/envs/vagen-lite/bin/python
SCO=/mnt/umm/users/yinbaiqiao/.sco/bin/sco
AFS=019ec9f9-6d12-7d49-aad4-864b15c9eb06
RUNS=/mnt/umm/users/yinbaiqiao/q38/runs
MX=/mnt/umm/users/yinbaiqiao/VAGEN-Lite-q38mx
MXHEAD=066e03babcdbe202242ab6331e2ef6f9c2620e85
ENVF=$KI/env_q38-mainrl-easi_2096244
H="timeout 900 $PY -I -B $KI/resub_helpers_hi.py"
NOTE="(PREREG_Q38 v2.5 section 4.8.6; image wc-dev:cci-20261125070041, HIGH; relaunch_hi2)"
TAG=${1:-}
CHECK=0; [ "${2:-}" = --check ] && CHECK=1
[ $# -eq 1 ] || { [ $# -eq 2 ] && [ "$CHECK" = 1 ]; } || { echo "REFUSE: usage: launch_tce1s2_qa.sh qa [--check]"; exit 1; }
case "$TAG" in
  qa)   TR=$RUNS/q38-tce1s2-qa;      PREFIX=q38-t2q; NJOBS=1 ;;
  *) echo "REFUSE: TAG must be qa"; exit 1 ;;
esac
SRC=$K/plans/$TAG/plan.json
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
  RAYON_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 GIT_OPTIONAL_LOCKS=0 CUDA_VISIBLE_DEVICES= RESUB_PRIORITY=HIGH
utc() { date -u +%FT%TZ; }
say() { echo "[$(utc)] $*"; }
renice -n 19 $$ > /dev/null 2>&1 || true
if [ "$CHECK" = 0 ]; then
  exec 9> "$K/launch_$TAG.lock"
  flock -n 9 || { say "REFUSE: launch_tce1s2_qa.sh $TAG already runs"; exit 1; }
fi
say "launch_tce1s2_qa $TAG $$ started (check $CHECK) $NOTE"

cores_ok() {
  local a b c
  a=$(awk '/^usage_usec/{print $2}' /sys/fs/cgroup/cpu.stat); sleep 5; b=$(awk '/^usage_usec/{print $2}' /sys/fs/cgroup/cpu.stat)
  c=$(awk -v a="$a" -v b="$b" 'BEGIN{printf "%.1f", (b-a)/5e6}')
  say "cores in use $c of 14"
  awk -v c="$c" 'BEGIN{exit !(c <= 11)}' || { say "REFUSE: cores in use $c > 11"; return 1; }
}
git_mx_ok() {
  local h b d
  h=$(git -C "$MX" rev-parse HEAD); b=$(git -C "$MX" symbolic-ref --short HEAD)
  d=$(git -C "$MX" status --porcelain --untracked-files=no | grep -v -E '^.. docs/' || true)
  say "q38mx HEAD $h branch $b"
  [ "$h" = "$MXHEAD" ] && [ "$b" = qwen38-mx ] && [ -z "$d" ] || { say "REFUSE: q38mx tree: $d"; return 1; }
}
pinned_ok() {  # $1 plan file: its sha256 is the one make_tce1s2_qa_plan.py recorded for this tag
  local want got
  want=$(awk -v p="$SRC" '$2 == p {print $1}' "$K/plans/PLANS.sha256")
  got=$(sha256sum "$1" | cut -d' ' -f1)
  [ -n "$want" ] && [ "$want" = "$got" ] || { say "REFUSE: plan $1 sha $got is not the recorded $want"; return 1; }
  say "plan sha ${got:0:12} = recorded"
}
order_ok() {  # the registration is on GitHub: every push mark names its commit
  grep -q "3031c89cfc7a1ada563eb2304a87b84717e8cc87" "$KT/k_tce1s2/prereg_pushed.txt" 2>/dev/null ||
    { say "REFUSE: PREREG v2.5 push mark absent ($KT/k_tce1s2/prereg_pushed.txt)"; return 1; }
  say "order: the registration's push marks are present"
}
fresh_ok() {  # this chain has never run (the dry run checks the result folders and the weights)
  [ ! -e "$TR" ] || { say "REFUSE: $TR exists"; return 1; }
}
no_create() {
  local i
  for i in $(seq 1 12); do
    ps -u "$(id -u)" -o args= | grep -q "[j]obs create" || return 0
    sleep 5
  done
  say "REFUSE: a sco jobs create still runs after 60 s"; return 1
}
dry_ok() {  # the chain's own evaluate step with sco faked (k_qa1127/dryrun_qa1127.py): DRY RUN OK and NJOBS jobs,
            # every EASI job with --no-stack-dump (plan qa_eval no_stack_dump = all 9; P0 / probe jobs have no thread)
  local L n
  L=$K/logs/dryrun_${TAG}_$(date -u +%Y%m%dT%H%M%SZ).txt
  ( cd "$MX" && env VAGEN_LITE_WORKTREE="$MX" PYTHONPATH="$MX" VAGEN_LITE_JOB_PRIORITY=HIGH timeout 300 nice -n 19 \
      "$PY" -I -B "$DRY" "$SRC" ) > "$L" 2>&1
  tail -n 1 "$L" | grep -q "^DRY RUN OK$" || { say "REFUSE: dry run $L not OK"; tail -n 5 "$L"; return 1; }
  n=$(grep -c '^qa_' "$L")
  [ "$n" = "$NJOBS" ] || { say "REFUSE: dry run $L has $n jobs, not $NJOBS"; return 1; }
  if grep '^    args: qa .* easi --benchmark ' "$L" | grep -v -q -- '--no-stack-dump$'; then
    say "REFUSE: an EASI job of $L lacks --no-stack-dump"; return 1
  fi
  say "dry run $L: $n jobs, OK"
}

[ -r "$ENVF" ] || { say "REFUSE: env file unreadable"; exit 1; }
git_mx_ok && pinned_ok "$SRC" && fresh_ok || exit 1
if ! order_ok; then [ "$CHECK" = 1 ] && say "check mode: the order gate refuses now (reported, the other checks go on)" || exit 1; fi
row=$(timeout 90 nice -n 19 "$SCO" afs dir-quota list -i "$AFS" 2>/dev/null | grep -E '[[:space:]]/users/yinbaiqiao[[:space:]]' || true)
say "quota row (printed, not judged): $row"
( cd "$MX" && nice -n 19 $H live --prefix "$PREFIX-" ) || { say "REFUSE: live $PREFIX-* job(s) or list unreadable"; exit 1; }
cores_ok || exit 1
dry_ok || exit 1
mapfile -d '' E < "$ENVF"
( cd "$MX" && env -i "${E[@]}" VAGEN_LITE_JOB_PRIORITY=HIGH nice -n 19 "$PY" -B "$RELAUNCH" --check run --plan "$SRC" 9>&- ) ||
  { say "REFUSE: relaunch_hi2 --check"; exit 1; }
[ "$CHECK" = 1 ] && { say "$TAG: check only, not started"; echo "$(utc) $TAG checks OK (check 1, nothing started)" >> "$K/launch_summary.txt"; exit 0; }
order_ok || exit 1
no_create || exit 1
fresh_ok || exit 1
mkdir "$TR" && cp "$SRC" "$TR/plan.json" && cmp -s "$SRC" "$TR/plan.json" || { say "REFUSE: could not copy the plan"; exit 1; }
pinned_ok "$TR/plan.json" || exit 1
echo "# $(utc) fresh start of the probe eval-only chain (PREREG_Q38 v2.5 section 4.8.6) $TAG by $K/launch_tce1s2_qa.sh via $RELAUNCH at priority HIGH (q38mx 066e03ba; plan sha in k_tce1s2_qa/plans/PLANS.sha256; the wrapper's \"260617 jobs were deleted first\" does not apply: this chain has had no job) $NOTE" >> "$TR/chain.log"
cd "$MX" || exit 1
setsid nohup env -i "${E[@]}" VAGEN_LITE_JOB_PRIORITY=HIGH nice -n 19 "$PY" -B "$RELAUNCH" run --plan "$TR/plan.json" >> "$TR/chain.log" 2>&1 < /dev/null 9>&- &
new=$!
cd "$K" || true
say "$TAG chain started pid $new"
want=$NJOBS; mx=$(python3 -I -B -c "import json; print(json.load(open('$TR/plan.json'))['max_eval_jobs'])"); [ "$want" -gt "$mx" ] && want=$mx
i=0
while :; do
  c=$(compgen -G "$TR/eval_runs/*/job/submission.json" | wc -l)
  [ "$c" -ge "$want" ] && break
  [ -d "/proc/$new" ] || { say "$TAG chain $new is gone with $c receipts"; break; }
  [ $i -ge 900 ] && { say "$TAG: $c receipts after 900 s (the chain keeps running)"; break; }
  sleep 10; i=$((i + 10))
done
say "$TAG: $c receipts; chain pid $new alive: $([ -d /proc/$new ] && echo yes || echo no)"
echo "$(utc) STARTED $TAG chain pid $new receipts $c" >> "$K/launch_summary.txt"
