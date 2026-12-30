#!/usr/bin/env bash
# Install LeRobot in the RoboCasa365 venv and clone the official policy forks.
# Each policy keeps its own venv so it cannot overwrite numpy==2.2.5.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${ROOT}/.venv/bin/python"
export UV_CACHE_DIR="${UV_CACHE_DIR:-${ROOT}/.uv-cache}"
export UV_LINK_MODE="${UV_LINK_MODE:-symlink}"
export UV_INDEX_URL="${UV_INDEX_URL:-https://pypi.org/simple}"
export GIT_HTTP_LOW_SPEED_LIMIT="${GIT_HTTP_LOW_SPEED_LIMIT:-1000}"
export GIT_HTTP_LOW_SPEED_TIME="${GIT_HTTP_LOW_SPEED_TIME:-60}"

if [[ ! -x "${PY}" ]]; then
  echo "Run setup_robocasa365.sh first" >&2
  exit 2
fi

# Keep RoboCasa's numeric pins. Kitchen venv uses CPU torch for LeRobot I/O.
# CUDA torch belongs in the isolated policy venvs (setup_policy_venv.sh).
# Prefer local wheels (Aliyun curl-resume into .wheels/) — PyPI/pytorch.org
# resets constantly on this node.
WHEEL_DIR="${ROOT}/.wheels"
if compgen -G "${WHEEL_DIR}/torch-*.whl" > /dev/null; then
  uv pip install --python "${PY}" "${WHEEL_DIR}"/torch-*.whl
  compgen -G "${WHEEL_DIR}/torchvision-*.whl" > /dev/null && \
    uv pip install --python "${PY}" "${WHEEL_DIR}"/torchvision-*.whl || true
  compgen -G "${WHEEL_DIR}/torchaudio-*.whl" > /dev/null && \
    uv pip install --python "${PY}" "${WHEEL_DIR}"/torchaudio-*.whl || true
else
  uv pip install --python "${PY}" \
    --index-url https://mirrors.aliyun.com/pytorch-wheels/cpu \
    --extra-index-url https://pypi.org/simple \
    'torch' 'torchvision' 'torchaudio'
fi

uv pip install --python "${PY}" \
  'lerobot==0.3.3' \
  'tianshou==0.4.10' \
  'datasets>=2.19.0,<=3.6.0' \
  'huggingface-hub' \
  'diffusers' \
  'av' \
  'einops' \
  'rerun-sdk' \
  || uv pip install --python "${PY}" --no-deps 'lerobot==0.3.3'

# Re-assert RoboCasa pins after the heavy stack.
uv pip install --python "${PY}" 'numpy==2.2.5' 'scipy==1.15.3' 'mujoco==3.3.1'

mkdir -p "${ROOT}/policies"
clone_policy() {
  local name="$1"
  local url="$2"
  local dest="${ROOT}/policies/${name}"
  if [[ -d "${dest}/.git" ]]; then
    echo "HAVE ${name}"
    return 0
  fi
  local i
  for i in 1 2 3 4 5; do
    if git clone --depth 1 "${url}" "${dest}"; then
      return 0
    fi
    echo "clone retry ${name} ${i}" >&2
    rm -rf "${dest}"
    sleep 3
  done
  echo "FAILED to clone ${name}" >&2
  return 1
}

clone_ok=0
clone_policy diffusion_policy https://github.com/robocasa-benchmark/diffusion_policy.git || true
clone_policy openpi https://github.com/robocasa-benchmark/openpi.git || true
clone_policy Isaac-GR00T https://github.com/robocasa-benchmark/Isaac-GR00T.git || true
[[ -d "${ROOT}/policies/diffusion_policy/.git" ]] && clone_ok=$((clone_ok + 1))
[[ -d "${ROOT}/policies/openpi/.git" ]] && clone_ok=$((clone_ok + 1))
[[ -d "${ROOT}/policies/Isaac-GR00T/.git" ]] && clone_ok=$((clone_ok + 1))

"${PY}" - <<'PY'
import json
out = {}
try:
    import torch
    out["torch"] = torch.__version__
    out["cuda"] = bool(torch.cuda.is_available())
except Exception as exc:
    out["torch_error"] = str(exc)
try:
    import lerobot
    out["lerobot"] = getattr(lerobot, "__version__", "unknown")
except Exception as exc:
    out["lerobot_error"] = str(exc)
print(json.dumps(out, indent=2))
PY

cat <<EOF
Eval stack clone/install finished (${clone_ok}/3 policy repos).
LeRobot:     ${PY} -c 'import lerobot; print(lerobot.__version__)'
Policies:    ${ROOT}/policies/{diffusion_policy,openpi,Isaac-GR00T}

Create a separate venv before 'pip install -e .' in a policy repo:
  bash ${ROOT}/setup_policy_venv.sh diffusion_policy
  bash ${ROOT}/setup_policy_venv.sh openpi
  bash ${ROOT}/setup_policy_venv.sh Isaac-GR00T

Do not install those extras into ${ROOT}/.venv.

Environment-level offscreen eval (no checkpoint):
  bash ${ROOT}/run_policy_eval.sh env --task PickPlaceCounterToCabinet --split target

Example Diffusion Policy eval after its own venv is ready:
  bash ${ROOT}/run_policy_eval.sh diffusion \\
    --checkpoint <ckpt> --task_set atomic --split target
EOF
