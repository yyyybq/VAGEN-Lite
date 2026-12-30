#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="${ROOT}/.venv"
export UV_CACHE_DIR="${UV_CACHE_DIR:-${ROOT}/.uv-cache}"
export UV_LINK_MODE="${UV_LINK_MODE:-copy}"
export UV_INDEX_URL="${UV_INDEX_URL:-https://pypi.org/simple}"

if ! command -v uv >/dev/null 2>&1; then
  echo "uv is required but was not found in PATH" >&2
  exit 2
fi

if [[ ! -x "${VENV}/bin/python" ]]; then
  py=""
  for candidate in python3.11 python3.13 python3; do
    if command -v "${candidate}" >/dev/null 2>&1; then
      py="$(command -v "${candidate}")"
      break
    fi
  done
  [[ -n "${py}" ]] || { echo "No supported Python 3 interpreter found" >&2; exit 2; }
  uv venv --python "${py}" "${VENV}"
fi

PY="${VENV}/bin/python"

# Official docs clone robosuite master. PyPI currently only has 1.5.2, which is
# close enough for imports after a small Kitchen kwargs shim. Install it without
# dependency resolution, then pin RoboCasa's numerical stack. mink 0.0.5
# publishes a stale numpy<2 marker; RoboCasa365 pins numpy==2.2.5, so mink is
# installed without deps.
uv pip install --python "${PY}" --no-deps 'robosuite==1.5.2'
uv pip install --python "${PY}" \
  'numpy==2.2.5' 'numba==0.61.2' 'scipy==1.15.3' 'mujoco==3.3.1'
uv pip install --python "${PY}" --no-deps \
  'mink==0.0.5' 'qpsolvers==4.3.1' 'quadprog==0.1.13'
uv pip install --python "${PY}" \
  Pillow opencv-python termcolor pytest tqdm pygame pyyaml imageio h5py lxml hidapi gymnasium

# Install the local source tree in editable mode. Heavy training/policy stacks
# (lerobot, tianshou) are deliberately layered separately when needed.
uv pip install --python "${PY}" --no-deps -e "${ROOT}/robocasa"

mkdir -p "${ROOT}/datasets" "${ROOT}/logs" "${ROOT}/eval"

cat <<EOF
RoboCasa365 setup complete.
Root:     ${ROOT}
Python:   ${PY}
Datasets: ${ROOT}/datasets

Next steps:
  source ${ROOT}/env.sh
  python ${ROOT}/smoke_test.py
  bash ${ROOT}/download_robocasa365.sh --assets tex
EOF
