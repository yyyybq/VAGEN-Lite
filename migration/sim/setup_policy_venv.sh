#!/usr/bin/env bash
# Isolated policy venv. Do not install these extras into the RoboCasa365 kitchen venv.
# Uses uv-managed CPython 3.11/3.10/3.12 — never kitchen Python 3.13.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NAME="${1:?usage: setup_policy_venv.sh diffusion_policy|openpi|Isaac-GR00T}"
SRC="${ROOT}/policies/${NAME}"
VENV="${SRC}/.venv"
ROBOMIMIC_SRC="${ROOT}/policies/robomimic"
export UV_CACHE_DIR="${UV_CACHE_DIR:-${ROOT}/.uv-cache}"
export UV_LINK_MODE="${UV_LINK_MODE:-symlink}"
export UV_INDEX_URL="${UV_INDEX_URL:-https://pypi.org/simple}"
export UV_CONCURRENT_DOWNLOADS="${UV_CONCURRENT_DOWNLOADS:-1}"

if [[ ! -d "${SRC}/.git" ]]; then
  echo "Clone ${NAME} first: bash ${ROOT}/setup_eval_stack.sh" >&2
  exit 2
fi

pick_python() {
  local ver p
  for ver in 3.11 3.10 3.12; do
    p="$(uv python find "${ver}" 2>/dev/null || true)"
    if [[ -n "${p}" && -x "${p}" ]]; then
      echo "${p}"
      return 0
    fi
  done
  # Last-resort: already-unpacked uv CPython 3.10 on this node.
  p="${HOME}/.local/share/uv/python/cpython-3.10-linux-x86_64-gnu/bin/python3.10"
  if [[ -x "${p}" ]]; then
    echo "${p}"
    return 0
  fi
  echo "Need CPython 3.10/3.11/3.12 (not kitchen 3.13). Try: uv python install 3.10" >&2
  return 1
}

clone_robomimic() {
  if [[ -d "${ROBOMIMIC_SRC}/.git" ]]; then
    echo "HAVE robomimic"
    return 0
  fi
  export GIT_HTTP_LOW_SPEED_LIMIT="${GIT_HTTP_LOW_SPEED_LIMIT:-1000}"
  export GIT_HTTP_LOW_SPEED_TIME="${GIT_HTTP_LOW_SPEED_TIME:-60}"
  local i
  mkdir -p "${ROOT}/policies"
  for i in 1 2 3 4 5; do
    rm -rf "${ROBOMIMIC_SRC}"
    if git -c http.version=HTTP/1.1 clone --depth 1 \
      https://github.com/robocasa-benchmark/robomimic.git "${ROBOMIMIC_SRC}"; then
      return 0
    fi
    echo "clone retry robomimic ${i}" >&2
    sleep 3
  done
  echo "FAILED to clone robomimic" >&2
  return 1
}

install_cuda_torch() {
  local py="$1"
  local wheel_dir="${ROOT}/.wheels/cu124"
  mkdir -p "${wheel_dir}"
  local torch_whl="${wheel_dir}/torch-2.6.0+cu124-cp310-cp310-linux_x86_64.whl"
  local vision_whl="${wheel_dir}/torchvision-0.21.0+cu124-cp310-cp310-linux_x86_64.whl"
  curl_wheel() {
    local url="$1" dest="$2"
    local attempt=1
    while true; do
      if curl -L -A 'Mozilla/5.0' --retry 20 --retry-delay 5 -C - \
        --connect-timeout 60 -o "${dest}" "${url}"; then
        [[ $(stat -c '%s' "${dest}") -gt 1048576 ]] && return 0
      fi
      if (( attempt >= 200 )); then
        echo "Failed to download ${dest}" >&2
        return 1
      fi
      echo "wheel transfer interrupted; resuming ${dest} (${attempt})" >&2
      attempt=$((attempt + 1))
      sleep 2
    done
  }
  echo "Fetching CUDA 12.4 torch wheels into ${wheel_dir}"
  curl_wheel 'https://download.pytorch.org/whl/cu124/torch-2.6.0%2Bcu124-cp310-cp310-linux_x86_64.whl' "${torch_whl}"
  curl_wheel 'https://download.pytorch.org/whl/cu124/torchvision-0.21.0%2Bcu124-cp310-cp310-linux_x86_64.whl' "${vision_whl}"
  uv pip install --python "${py}" \
    --index-url https://download.pytorch.org/whl/cu124 \
    --extra-index-url https://pypi.org/simple \
    "${torch_whl}" "${vision_whl}"
  "${py}" - <<'PY'
import torch
ok = torch.cuda.is_available()
print("torch", torch.__version__, "cuda", ok,
      "device", torch.cuda.get_device_name(0) if ok else None)
raise SystemExit(0 if ok else 3)
PY
}

install_kitchen_stack() {
  local py="$1"
  uv pip install --python "${py}" --no-deps 'robosuite==1.5.2'
  uv pip install --python "${py}" \
    'numpy==2.2.5' 'numba==0.61.2' 'scipy==1.15.3' 'mujoco==3.3.1'
  uv pip install --python "${py}" --no-deps \
    'mink==0.0.5' 'qpsolvers==4.3.1' 'quadprog==0.1.13'
  uv pip install --python "${py}" \
    Pillow opencv-python-headless termcolor tqdm pygame pyyaml imageio imageio-ffmpeg \
    h5py lxml hidapi gymnasium 'gym>=0.23,<0.27'
  # Editable robocasa walks the asset tree on this filesystem and can hang;
  # eval uses PYTHONPATH=${ROOT}/robocasa instead.
}

if [[ ! -x "${VENV}/bin/python" ]]; then
  BASE_PY="$(pick_python)"
  echo "Creating ${VENV} with ${BASE_PY} ($("${BASE_PY}" -V))"
  uv venv --python "${BASE_PY}" "${VENV}"
fi
PY="${VENV}/bin/python"

case "${NAME}" in
  diffusion_policy)
    clone_robomimic
    install_cuda_torch "${PY}"
    install_kitchen_stack "${PY}"
    uv pip install --python "${PY}" --no-deps -e "${ROBOMIMIC_SRC}"
    uv pip install --python "${PY}" \
      hydra-core omegaconf dill einops diffusers transformers \
      accelerate timm zarr numcodecs av click psutil ftfy regex \
      'tianshou==0.4.10' six matplotlib tensorboardX pandas scikit-image pyarrow numpydantic \
      'protobuf>=5.28,<6' 'wandb>=0.19,<0.22'
    uv pip install --python "${PY}" --no-deps -e "${SRC}"
    # Re-assert kitchen pins after the heavy stack.
    uv pip install --python "${PY}" 'numpy==2.2.5' 'scipy==1.15.3' 'mujoco==3.3.1'
    ;;
  openpi)
    install_cuda_torch "${PY}"
    install_kitchen_stack "${PY}"
    uv pip install --python "${PY}" -e "${SRC}"
    uv pip install --python "${PY}" -e "${SRC}/packages/openpi-client"
    ;;
  Isaac-GR00T)
    install_cuda_torch "${PY}"
    install_kitchen_stack "${PY}"
    uv pip install --python "${PY}" -e "${SRC}[base]"
    ;;
  *)
    echo "Unknown policy: ${NAME}" >&2
    exit 2
    ;;
esac

echo "Policy venv ready: ${VENV}/bin/python ($("${PY}" -V))"
echo "Keep this venv separate from ${ROOT}/.venv (kitchen / Python 3.13)."
