#!/bin/bash
# sync.sh BUNDLE: bring the cluster run copy to the bundle's branch tip; the scp'd copies are first compared with it
B=/mnt/umm/users/yinbaiqiao; K=$B/q38/tmp_tests/k_ca; C=$B/VAGEN-Lite-q38-ca; export HOME=$B/q38/tmp_tests
G="git -c safe.directory=* -C $C"
$G fetch -q $K/$1 qwen38-cont-action || exit 1
bad=0; for f in $($G status --porcelain | awk '{print $2}'); do
  [ -d $C/$f ] && { echo "folder $f"; continue; }
  if ! $G show FETCH_HEAD:$f 2>/dev/null | cmp -s - $C/$f; then echo "DIFFERS $f"; bad=1; fi; done
[ $bad = 0 ] || exit 1
mkdir -p $K/moved_$(date -u +%H%M%S); M=$(ls -d $K/moved_* | tail -1)
for f in $($G status --porcelain | grep '^??' | awk '{print $2}'); do mkdir -p $M/$(dirname $f); mv $C/$f $M/$f; done
$G checkout -q -- . && $G merge -q --ff-only FETCH_HEAD; $G log --oneline -1; $G status --porcelain | head -5; echo "synced"
