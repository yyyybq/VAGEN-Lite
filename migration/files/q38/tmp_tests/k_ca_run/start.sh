#!/bin/bash
# start one chain: start.sh [--check] NAME...   (K/plans/NAME/plan.json -> its tr; each at most once; log K/start.log)
# gates: tree = plan commit and clean, plan's tr fresh, quota, cores, no live job of the same names, relaunch --check,
# and for an 8-card job the bad node held by others (else exit 7: a holder job goes first, user 2026-12-27).
set -u
. /mnt/umm/users/yinbaiqiao/q38/tmp_tests/k_ca_run/env.sh
MX=/mnt/umm/users/yinbaiqiao/VAGEN-Lite-q38mx; T="$Q/tmp_tests"
MAXUSED=${MAXUSED:-17}
say() { echo "$(date -u +%FT%TZ) $*"; }
CHECK=0; [ "${1:-}" = --check ] && { CHECK=1; shift; }
G="env HOME=$Q/tmp_tests git -c safe.directory=* -C $CA"
quota() {
  local row; for i in 1 2 3; do
    row=$(timeout 90 /mnt/umm/users/yinbaiqiao/.sco/bin/sco afs dir-quota list -i 019ec9f9-6d12-7d49-aad4-864b15c9eb06 2>/dev/null | grep -E "[[:space:]]/users/yinbaiqiao[[:space:]]") && break; sleep 10; done
  echo "$row" | awk -v m=$MAXUSED 'function tb(v,u){u=toupper(u);return u=="TB"?v:u=="GB"?v/1024:u=="PB"?v*1024:-1}
    {n=0;for(i=1;i<NF;i++)if($(i+1)~/^(PB|TB|GB)$/)val[++n]=tb($i,$(i+1))} END{if(n<2){print "quota unreadable";exit 3} printf "quota %.0f TB used %.0f TB\n",val[1],val[2]; exit (val[2]<=m && val[1]-val[2]-0.5>=1.5)?0:4}'
}
cores() { local a b; a=$(awk '/^usage_usec/{print $2}' /sys/fs/cgroup/cpu.stat); sleep 4; b=$(awk '/^usage_usec/{print $2}' /sys/fs/cgroup/cpu.stat)
  awk -v a=$a -v b=$b 'BEGIN{c=(b-a)/4e6; printf "cores in use %.1f of 14\n",c; exit c<=11?0:1}'; }
rc=0
quota || { say "REFUSE quota"; exit 4; }
cores || { say "REFUSE cores"; exit 1; }
for N in "$@"; do
  P=$K/plans/$N/plan.json; [ -f $P ] || { say "REFUSE no $P"; exit 1; }
  read -r TR COMMIT PRE BIG <<< "$($PY -I -B -c 'import json,sys; p=json.load(open(sys.argv[1])); print(p["tr"], p["commit"], p["job_prefix"], int(not p.get("eval_only")))' $P)"
  H=$($G rev-parse HEAD); case $H in $COMMIT*) ;; *) say "REFUSE tree $H, plan $COMMIT"; exit 1 ;; esac
  [ -z "$($G status --porcelain --untracked-files=no)" ] || { say "REFUSE tree not clean"; exit 1; }
  [ ! -e $TR/progress.json ] && [ ! -e $TR/plan.json ] || { say "REFUSE $TR was started before"; exit 1; }
  [ -z "$(pgrep -f -- "$TR/plan.json")" ] || { say "REFUSE a process runs $TR/plan.json"; exit 1; }
  if [ $BIG = 1 ]; then ( cd $MX && $PY -I -B $T/k_cr/bad_node_busy.py ) || { say "bad node not held by others: holder first"; exit 7; }; fi
  ( cd $CA && env -i "${E[@]}" nice -n 19 $VPY -B $HI2 --check run --plan $P ) || { say "REFUSE relaunch check"; exit 1; }
  say "$N: checks ok -> $TR"
  [ $CHECK = 1 ] && continue
  mkdir -p $TR && cp $P $TR/plan.json
  echo "# $(date -u +%FT%TZ) start of $N by $K/start.sh (tree $H, HIGH, image cci-20261125070041; user 2026-12-28 直接上卡)" >> $TR/chain.log
  cd $CA && setsid nohup env -i "${E[@]}" nice -n 19 $VPY -B $HI2 run --plan $TR/plan.json >> $TR/chain.log 2>&1 < /dev/null &
  PID=$!; echo "$(date -u +%FT%TZ) STARTED $N pid $PID tr $TR" | tee -a $K/started.txt
  for i in $(seq 1 60); do
    ls $TR/*/job*/submission.json $TR/*/*/job*/submission.json 2>/dev/null | grep -q . && break; pgrep -f -- "$TR/plan.json" >/dev/null || { say "$N: chain gone"; tail -5 $TR/chain.log | cut -c1-300; rc=1; break; }; sleep 5; done
  ls $TR/*/job*/submission.json $TR/*/*/job*/submission.json 2>/dev/null
done
exit $rc
