#!/bin/bash
# k_ca_nt: a copy of k_tce1s2_nt/src (only read) with the continuous JSON action
set -euo pipefail
Q=/mnt/umm/users/yinbaiqiao/q38/tmp_tests; B=$Q/k_tce1s2_nt; K=$Q/k_ca_nt
[ ! -e $K ] || { echo "REFUSE: $K exists"; exit 1; }
mkdir -p $K/logs $K/tests $K/diffs
cp -p $B/SOURCE_COMMIT $K/; tar -C $B -cf - --exclude=__pycache__ src | tar -C $K -xpf -
cp -p $B/tests/*.py $K/tests/
diff -r --exclude=__pycache__ $B/src $K/src && echo "copy identical"
/mnt/umm/users/yinbaiqiao/.conda/envs/vagen-lite/bin/python -I -B $Q/k_ca/nt_patch.py $K/src
diff -ru --exclude=__pycache__ $B/src $K/src > $K/diffs/k_ca_nt.diff || true
grep -c '^[+-]' $K/diffs/k_ca_nt.diff
