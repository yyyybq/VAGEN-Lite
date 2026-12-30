#!/bin/bash
# dry run of one plan: dry.sh NAME   (log in K/dry/NAME.log; prints only the result lines)
. /mnt/umm/users/yinbaiqiao/q38/tmp_tests/k_ca_run/env.sh
N=$1; P=$K/plans/$N/plan.json; O=$K/dry/$N; mkdir -p $K/dry
[ ! -e $O ] || O=$O.$(date -u +%H%M%S)
cd $CA
case $N in
  *rl_*) T=$Q/tmp_tests/k_q5/gen/dryrun_b3000.py ;;
  *) T=$K/dryrun_sft.py ;;
esac
mkdir -p $O
env -i "${E[@]}" nice -n 19 $VPY -B $T $P $O > $O.log 2>&1
grep -E "^\[FAIL\]|^RESULT|sft_eval jobs|evaluate jobs|^\[ok\]   (contract|sft_format_example|lf_given)|Traceback|Error" $O.log | cut -c1-400
echo "$N -> $O.log"
