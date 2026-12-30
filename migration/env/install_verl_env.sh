#!/bin/bash
# The environment of the SFT, the RL and the evaluation, at $B/q38/envs/verl: Python 3.12.15, torch cu130, vLLM 0.28,
# transformers 5.10.4, verl (our copy) and LLaMA-Factory.  env/q38/install_env.sh with this machine's paths, the two
# packages added on 2026-11-20 (LLaMA-Factory, trl) and pinned by freeze_verl.txt at the end.
#   bash migration/env/install_verl_env.sh           no GPU needed; about 20 GB; restore.sh first (it fetches the sources)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
. "${VAGEN_ENV:-$here/../../../env.sh}"
Q=$B/q38 PEAR=$B/q38/src/pear VERL=$B/VAGEN-Lite-q38-ca/verl LF=$B/q38/src/LlamaFactory-b4e4d3fc ENV=$B/q38/envs/verl
PY=$ENV/bin/python UV_VERSION=0.12.24 PYTHON_VERSION=3.12.15
for d in "$PEAR/pyproject.toml" "$VERL/setup.py" "$LF/pyproject.toml"; do [ -e "$d" ] || { echo "missing $d: run restore.sh first"; exit 1; }; done
export UV_CACHE_DIR=$Q/cache/uv UV_PYTHON_INSTALL_DIR=$Q/envs/uv-python UV_TOOL_DIR=$Q/cache/uv_tools PIP_CACHE_DIR=$Q/cache/pip
mkdir -p "$Q"/{tools,cache,envs,wheels/src,logs}
step() { echo; echo "=== $(date -u +%FT%TZ) $*"; }

step "uv $UV_VERSION"
UV=$Q/tools/uv-$UV_VERSION/bin/uv
[ -x "$UV" ] || "${BOOT_PYTHON:-python3}" -m pip install -q --no-deps --target "$Q/tools/uv-$UV_VERSION" "uv==$UV_VERSION"

step "python $PYTHON_VERSION"
"$UV" python install "$PYTHON_VERSION"
[ -x "$PY" ] || "$UV" venv --python "$PYTHON_VERSION" "$ENV"

export UV_CONSTRAINT=$PEAR/scripts/install/verl/constraints.txt UV_OVERRIDE=$PEAR/scripts/install/verl/overrides.txt
step "packages (pear's verl extra, verl's requirements)"
"$UV" pip install --python "$PY" --torch-backend=cu130 -r "$PEAR/pyproject.toml" --extra verl -r "$VERL/requirements.txt"
"$UV" pip install --python "$PY" --no-deps -e "$VERL" -e "$PEAR"
"$UV" pip install --python "$PY" --find-links https://flashinfer.ai/whl/flashinfer-cubin/ -r "$PEAR/pyproject.toml" --extra verl_gpu
T=$("$PY" -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")/nvidia/cu13
ln -sfn lib "$T/lib64"
for l in "$T"/lib/lib*.so.[0-9]*; do u=${l%%.so.*}.so; [ -e "$u" ] || ln -s "${l##*/}" "$u"; done
"$UV" pip install --python "$PY" --no-deps --prerelease=allow flash-attn-4
"$UV" pip install --python "$PY" scipy

step "LLaMA-Factory and trl (no dependencies)"
"$UV" pip install --python "$PY" --no-deps "$LF" "trl==0.24.0"

step "versions as on the old machine (freeze_verl.txt)"
# the resolver may have picked newer versions than in November: put every plain name==version of the list back
grep -E '^[A-Za-z0-9_.-]+==[^ ]+$' "$here/freeze_verl.txt" > "$Q/cache/pins.txt"
"$UV" pip freeze --python "$PY" | grep -E '^[A-Za-z0-9_.-]+==' | sort > "$Q/cache/have.txt"
comm -23 <(sort "$Q/cache/pins.txt") "$Q/cache/have.txt" > "$Q/cache/differ.txt"
if [ -s "$Q/cache/differ.txt" ]; then
  cat "$Q/cache/differ.txt"
  env -u UV_CONSTRAINT -u UV_OVERRIDE "$UV" pip install --python "$PY" --no-deps --prerelease=allow --torch-backend=cu130 \
    --find-links https://flashinfer.ai/whl/flashinfer-cubin/ -r "$Q/cache/differ.txt"
fi

step "flash-attn 2.8.3.post1: source for build_flash_attn.sh"
"${BOOT_PYTHON:-python3}" -m pip download -q --no-deps --no-binary :all: --no-build-isolation "flash-attn==2.8.3.post1" -d "$Q/wheels/src" ||
  curl -fL -o "$Q/wheels/src/flash_attn-2.8.3.post1.tar.gz" https://github.com/Dao-AILab/flash-attention/archive/refs/tags/v2.8.3.post1.tar.gz
ls "$Q/wheels/src"
echo "next: bash migration/env/build_flash_attn.sh (a GPU machine)"
