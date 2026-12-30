#!/bin/bash
# render_prep.sh NAME PER_FAMILY|none : demojob.sh + one change in the job's own launch.sh: extract without changing the
# files' owner (the new image maps the archive's user name to uid 20325, which the shared disk refuses).  Submits nothing.
set -eu
T=/mnt/umm/users/yinbaiqiao/q38/tmp_tests; J=/mnt/umm/users/yinbaiqiao/q38/sft/$1/job
bash $T/k_ca/demojob.sh "$1" "$2" > /dev/null
[ "$(grep -c '&& tar -xzf ' $J/launch.sh)" = 1 ] || { echo "REFUSE: tar line"; exit 1; }
cp $J/launch.sh $J/launch.sh.orig
sed -i 's#&& tar -xzf #\&\& tar --no-same-owner -xzf #' $J/launch.sh
diff $J/launch.sh.orig $J/launch.sh | cut -c1-150 || true
( cd $J && sha256sum source.tar.gz launch.sh > SHA256SUMS && sha256sum -c SHA256SUMS && bash -n launch.sh && echo "syntax ok" )
