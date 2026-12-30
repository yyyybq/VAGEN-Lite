#!/bin/bash
# Prepare one near-transfer job (RoboCasa365, no history then history, one 1-card job) for one weight of the
# continuous-action groups (PREREG_Q38 v2.6 section 4.9.2, report only).  PREPARE ONLY: tests/prepare_guarded.py refuses
# every sco call; submission with nt_submit.py.  Every weight has its own copy of k_ca_nt/src, so a running job's files
# never change.
#   nt_weight.sh NAME WEIGHTS VAL_ENV GROUP REWARD STEP MAIN_NAME [SMOKE_ROWS]
# SMOKE_ROWS: only that many instances, spread evenly over the 600 (NAME must then start with Q38CA-smoke).
set -uo pipefail
[ $# -ge 7 ] || { sed -n 2,9p "$0"; exit 2; }
NAME=$1 W=$2 VE=$3 GROUP=$4 REWARD=$5 STEP=$6 MAIN=$7 ROWS=${8:-0}
T=/mnt/umm/users/yinbaiqiao/q38/tmp_tests; B=$T/k_ca_nt; K=$T/k_ca_nt_runs/$NAME; R=/mnt/umm/users/yinbaiqiao/q38/runs
PY=/mnt/umm/users/yinbaiqiao/q38/envs/verl/bin/python; N=$K/src/downstream/n/nm_starts.json
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
die() { echo "REFUSE: $*"; exit 1; }
[ ! -e "$K" ] || die "$K exists"
[ -f "$W/config.json" ] && [ -f "$W/model.safetensors.index.json" ] || die "weights folder incomplete: $W"
case "$W" in */global_step_*) [ -e "${W%/actor/huggingface}/COMPLETE" ] || die "no COMPLETE for $W";; esac
FMT=$(grep -oE "prompt_format_example: *[A-Za-z_]+" "$VE" | awk '{print $2}' | sort -u)
case "$GROUP" in Q38CAD) want=json_delta;; Q38CAT) want=json_delta_think;; *) die "group $GROUP";; esac
[ "$FMT" = "$want" ] || die "$VE has prompt_format_example '$FMT', group $GROUP needs $want"
if [ "$ROWS" != 0 ]; then case "$NAME" in Q38CA-smoke*) ;; *) die "SMOKE_ROWS with a non-smoke name";; esac; fi
mkdir -p "$K/tests" "$K/logs" || exit 1
cp -p "$B/SOURCE_COMMIT" "$K/" && cp -p "$B/tests/prepare_guarded.py" "$K/tests/" && tar -C "$B" -cf - --exclude=__pycache__ src diffs | tar -C "$K" -xpf - || die "copy failed"
diff -rq --exclude=__pycache__ "$B/src" "$K/src" && diff -rq "$B/diffs" "$K/diffs" || die "the copy differs"
"$PY" -I -B - "$K/spec.json" "$NAME" "$W" "$VE" "$GROUP" "$REWARD" "$STEP" "$MAIN" <<'PYEOF'
import json, sys
f, name, w, ve, group, reward, step, main = sys.argv[1:]
json.dump([{"name": name, "path": w, "val_env": ve, "group": group, "seed": None if reward == "SFT" else 1, "reward": reward,
            "step": int(step), "sft": None, "base": "Q38B", "main_name": main}], open(f, "w"), indent=1)
PYEOF
if [ "$ROWS" != 0 ]; then
  I=$("$PY" -I -B -c 'import sys; sys.path[:0]=[sys.argv[1]+"/n", sys.argv[1]]; import nm_q38_jobs as m; print(m.INSTANCES)' "$K/src/downstream") || die "INSTANCES"
  awk -v n="$(wc -l < "$I")" -v k="$ROWS" 'int(NR*k/n) > int((NR-1)*k/n)' "$I" > "$K/instances_smoke.jsonl"
  [ "$(wc -l < "$K/instances_smoke.jsonl")" = "$ROWS" ] || die "smoke rows"
  sed -i "s|^INSTANCES = .*|INSTANCES = Path(\"$K/instances_smoke.jsonl\")  # smoke|" "$K/src/downstream/n/nm_q38_jobs.py"
  diff "$B/src/downstream/n/nm_q38_jobs.py" "$K/src/downstream/n/nm_q38_jobs.py"
fi
"$PY" -I -B "$K/src/downstream/n/nm_starts.py" make --spec "$K/spec.json" --append --out "$N" > "$K/logs/make.txt" 2>&1 || { tail -5 "$K/logs/make.txt"; die "make"; }
"$PY" -I -B "$K/src/downstream/n/nm_starts.py" check --starts "$N" > "$K/logs/check.txt" 2>&1; echo "check rc=$?"; tail -n 3 "$K/logs/check.txt" | cut -c1-200
"$PY" -I -B "$K/tests/prepare_guarded.py" "$K/src/downstream" --names "$NAME" --version both --jobs "$R/q38-nt/jobs" \
  --nm-out "$R/q38-nt/nm" --n3-out "$R/q38-nt/n3" --pool h800 > "$K/logs/prepare.txt" 2>&1; rc=$?
grep -vE "env" "$K/logs/prepare.txt" | tail -n 3 | cut -c1-300; echo "prepare rc=$rc -> $R/q38-nt/jobs/${NAME}_both"
exit $rc
