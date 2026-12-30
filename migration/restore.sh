#!/bin/bash
# Lays the paused experiment out on a new machine, as it was on the old one.  Run it from a clone at ROOT/VAGEN-Lite:
#   git clone -b qwen38-cont-action https://github.com/yyyybq/VAGEN-Lite.git ROOT/VAGEN-Lite
#   bash ROOT/VAGEN-Lite/migration/restore.sh --link        the old path /mnt/umm/users/yinbaiqiao becomes a link to ROOT
#                                                           (needs root once; nothing is rewritten; recommended)
#   bash ROOT/VAGEN-Lite/migration/restore.sh --relocate    without root: the old path is rewritten to ROOT everywhere
# Never overwrites a file that is there; may be run again.  Needs git, tar, python3 >= 3.8 and access to github.com.
set -euo pipefail
OLD=/mnt/umm/users/yinbaiqiao
M=$(cd "$(dirname "$(readlink -f "$0")")" && pwd) REPO=$(dirname "$M") ROOT=$(dirname "$REPO")
CA=a859e444f3ce985e9fec3e84f341252fea8d4349 MX=066e03babcdbe202242ab6331e2ef6f9c2620e85
GH=${VAGEN_GITHUB:-https://github.com/yyyybq}
die() { echo "restore.sh: $*" >&2; exit 1; }
say() { echo "== $*"; }
MODE=${1:-}
case $MODE in --link|--relocate) ;; *) sed -n 2,9p "$0"; exit 2 ;; esac
[ "$(basename "$REPO")" = VAGEN-Lite ] || die "clone the repository to a folder named VAGEN-Lite (this one is $REPO)"
if [ -f "$ROOT/.vagen_restore" ] && [ "$(cat "$ROOT/.vagen_restore")" != "$MODE" ]; then die "$ROOT was restored with $(cat "$ROOT/.vagen_restore")"; fi

if [ "$MODE" = --link ]; then
  if [ "$(readlink -f "$OLD" 2>/dev/null)" != "$(readlink -f "$ROOT")" ]; then
    [ ! -e "$OLD" ] && [ ! -L "$OLD" ] || die "$OLD exists and is not $ROOT"
    S=; [ "$(id -u)" = 0 ] || S=sudo
    $S mkdir -p "$(dirname "$OLD")" && $S ln -s "$ROOT" "$OLD" || die "cannot make $OLD (no root? use --relocate)"
  fi
  P=$OLD; say "$OLD -> $ROOT"
else
  P=$ROOT; say "paths will be rewritten to $ROOT"
fi

say "archives"
(cd "$M/archives" && sha256sum -c --quiet SHA256SUMS) || die "an archive is damaged"
if [ ! -f "$ROOT/.vagen_restore" ]; then  # a second run never puts old paths back into rewritten files
  for a in "$M"/archives/*.tar.gz; do tar xzf "$a" -C "$ROOT" --skip-old-files --no-same-owner; echo "   $(basename "$a")"; done
  (cd "$M/files" && tar cf - .) | tar xf - -C "$ROOT" --skip-old-files --no-same-owner
fi

checkout() {  # checkout FOLDER BRANCH COMMIT: a run folder at exactly this commit, with its verl
  local d=$ROOT/$1
  if [ ! -e "$d/.git" ]; then
    git clone -q --no-checkout "$REPO" "$d"
    git -C "$d" remote set-url origin "$GH/VAGEN-Lite.git"
    git -C "$d" cat-file -e "$3^{commit}" 2>/dev/null || git -C "$d" fetch -q origin "$2"
    git -C "$d" checkout -q -B "$2" "$3"
  fi
  if [ ! -e "$d/verl/.git" ]; then
    git -C "$d" submodule init -q verl
    git -C "$d" config submodule.verl.url "$GH/verl.git"  # this commit still names a folder of the old machine
    git -C "$d" submodule update -q verl
  fi
  echo "   $1 $(git -C "$d" rev-parse --short HEAD), verl $(git -C "$d/verl" rev-parse --short HEAD)"
}
source_at() {  # source_at FOLDER URL COMMIT
  local d=$ROOT/q38/src/$1
  if [ ! -e "$d/.git" ]; then
    mkdir -p "$d"; git -C "$d" init -q; git -C "$d" remote add origin "$2"
    git -C "$d" fetch -q --depth 1 origin "$3"; git -C "$d" checkout -q FETCH_HEAD
  fi
  [ "$(git -C "$d" rev-parse HEAD)" = "$3" ] || die "$d is not at $3"
  echo "   $1 ${3:0:8}"
}
say "code folders"
checkout VAGEN-Lite-q38-ca qwen38-cont-action $CA
checkout VAGEN-Lite-q38mx qwen38-mx $MX
source_at pear https://github.com/mit-han-lab/pear.git f32aa1f7c2ec9c3f45630cc9f8541b3201e8e087
source_at LlamaFactory-b4e4d3fc https://github.com/hiyouga/LLaMA-Factory.git b4e4d3fcb2a5a13ce6b9431d395e3939f84b8ec1

if [ "$MODE" = --relocate ]; then say "rewriting paths"; python3 -I -B "$M/relocate.py" --root "$ROOT"; fi
[ -f "$ROOT/env.sh" ] || sed "s#@B@#$P#" "$M/env/env.template.sh" > "$ROOT/env.sh"
# the tools of k_ca_run read their settings from this list (NUL between the entries); nothing secret in it
L=$ROOT/q38/tmp_tests/k_image/env_gb_3478567
if [ ! -e "$L" ]; then
  mkdir -p "$(dirname "$L")"
  printf "%s\\0" HOME="$HOME" LANG=C.UTF-8 PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES= PYTHONPATH="$P/VAGEN-Lite-q38-ca:$P/VAGEN-Lite-q38-ca/verl" \
    VAGEN_LITE_WORKTREE="$P/VAGEN-Lite-q38-ca" PYTHONDONTWRITEBYTECODE=1 GIT_OPTIONAL_LOCKS=0 OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 > "$L"
fi
mkdir -p "$ROOT"/{InteriorGS_ply,InteriorGS_meta,local_jobs,q38/{envs,wheels,logs}}
echo "$MODE" > "$ROOT/.vagen_restore"
say "done.  Settings: $ROOT/env.sh.  What is still missing:"
python3 -I -B "$M/check.py" --root "$ROOT" || true
