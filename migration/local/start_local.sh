#!/bin/bash
# Start, or go on with, one training chain on this machine (no job service).  Every chain runs at most once.
#   start_local.sh [--check] new NAME|PLAN.json   a run that never started: NAME is a folder of k_ca_run/plans
#   start_local.sh [--check] go  FOLDER           go on from FOLDER/progress.json (FOLDER: the run's own folder)
#   start_local.sh status                         the queue and the chains that run
#   start_local.sh stop FOLDER                    ends the chain; its jobs go on (stop them: local_jobs.py stop JOB_ID)
# --check: only the checks.  Settings: <root>/env.sh (written by restore.sh).
set -uo pipefail
L=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
. "${VAGEN_ENV:-$L/../../../env.sh}" || exit 1
Q=$B/q38 PY=${VAGEN_CHAIN_PYTHON:-$B/q38/envs/verl/bin/python}
die() { echo "REFUSE: $*"; exit 1; }
chains() { pgrep -u "$(id -u)" -af "[r]elaunch_local.py .*--plan $1" || true; }
why() { "$PY" -I -B -c 'import json,sys
for k,v in json.load(open(sys.argv[1]+"/progress.json"))["steps"].items():
    if v.get("state")=="failed": print("  step", k, "failed:", v.get("error"))' "$1"; }
field() { "$PY" -I -B -c 'import json,sys; p=json.load(open(sys.argv[1])); print(*[p[k] for k in sys.argv[2:]])' "$@"; }  # a chain is known by the folder its plan names
CHECK=0; [ "${1:-}" = --check ] && { CHECK=1; shift; }
CMD=${1:-} ARG=${2:-}
case $CMD in
  status) "$PY" -B "$L/local_jobs.py" list; echo "chains:"; chains ""; exit 0 ;;
  stop) [ -f "$ARG/plan.json" ] || die "no $ARG/plan.json"
        P=$(chains "$(field "$ARG/plan.json" tr)/plan.json" | awk '{print $1}'); [ -n "$P" ] || die "no chain runs $ARG"
        kill $P; echo "stopped chain $P; jobs still running:"; "$PY" -B "$L/local_jobs.py" list | grep RUNNING; exit 0 ;;
  new) PLAN=$ARG; [ -f "$PLAN" ] || PLAN=$Q/tmp_tests/k_ca_run/plans/$ARG/plan.json ;;
  go) PLAN=$ARG/plan.json; [ -f "$ARG/progress.json" ] || die "no $ARG/progress.json: this run never started (use new)" ;;
  *) sed -n 2,9p "$0"; exit 2 ;;
esac
[ -f "$PLAN" ] || die "no plan $PLAN"
read -r TR COMMIT <<< "$(field "$PLAN" tr commit)"
[ "$CMD" = new ] && { [ ! -e "$TR/progress.json" ] && [ ! -e "$TR/plan.json" ] || die "$TR was started before (use go)"; }
[ "$CMD" = go ] && { [ "$(readlink -f "$TR")" = "$(readlink -f "$ARG")" ] || die "the plan's folder is $TR, not $ARG"; PLAN=$TR/plan.json; }
TREE=
for t in "$B/VAGEN-Lite-q38-ca" "$B/VAGEN-Lite-q38mx"; do
  case $(git -C "$t" rev-parse HEAD 2>/dev/null) in "$COMMIT"*) TREE=$t ;; esac
done
[ -n "$TREE" ] || die "no run folder is at the plan's commit $COMMIT"
[ -z "$(git -C "$TREE" status --porcelain --untracked-files=no)" ] || die "$TREE has changed files"
E=(HOME="$HOME" USER="$(id -un)" LANG=C.UTF-8 PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
   VAGEN_LITE_WORKTREE="$TREE" PYTHONPATH="$TREE:$TREE/verl" PYTHONDONTWRITEBYTECODE=1 GIT_OPTIONAL_LOCKS=0
   OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
   CUDA_VISIBLE_DEVICES= VAGEN_LITE_JOB_PRIORITY=HIGH)
for v in VAGEN_LOCAL_JOBS VAGEN_LOCAL_GPUS VAGEN_LOCAL_RENDERER_CARD VAGEN_LOCAL_PORT TRAIN_CC TRAIN_CXX TRAIN_CUDA_HOME \
         Q38_CUDA_COMPAT Q38_CUDA_COMPAT_DIR LD_LIBRARY_PATH HF_HOME TMPDIR; do
  [ -n "${!v:-}" ] && E+=("$v=${!v}")
done
RUN=(env -i "${E[@]}" "$PY" -B "$L/relaunch_local.py")
cd "$TREE" || exit 1
"${RUN[@]}" --check run --plan "$PLAN" || die "relaunch_local --check"
echo "checks ok: $PLAN -> $TR (code $TREE)"
[ $CHECK = 1 ] && exit 0
mkdir -p "$TR"; [ "$CMD" = new ] && cp "$PLAN" "$TR/plan.json"
echo "# $(date -u +%FT%TZ) $CMD on $(hostname) by start_local.sh (code $(git rev-parse HEAD))" >> "$TR/chain.log"
setsid nohup "${RUN[@]}" run --plan "$TR/plan.json" >> "$TR/chain.log" 2>&1 < /dev/null &
sleep 8
[ -n "$(chains "$TR/plan.json")" ] || { echo "the chain ended at once:"; tail -3 "$TR/chain.log" | cut -c1-300; why "$TR"; exit 1; }
echo "started; follow $TR/PROGRESS.md and $TR/chain.log"
