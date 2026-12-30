#!/bin/bash
# On a GPU machine: does the environment run on this driver, then build and install flash-attn 2.8.3.post1.
#   bash migration/env/build_flash_attn.sh           needs install_compilers.sh and install_verl_env.sh; 10-40 minutes
# A copy of the old machine's wheel in $B/q38/wheels is used instead of a build.
# A driver older than 580 needs NVIDIA's cuda-compat-13-0 (580.196.07): unpack it to $B/q38/envs/cuda-compat/13-0; the job
# script then puts it on the library path by itself.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
. "${VAGEN_ENV:-$here/../../../env.sh}"
Q=$B/q38 PY=$B/q38/envs/verl/bin/python
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
"$PY" -I -B - <<'PYEOF'
import torch
assert torch.cuda.is_available(), "torch cu130 sees no card: driver older than 580? see the head of this script"
x = torch.randn(1024, 1024, device="cuda"); print("matmul ok", float((x @ x).sum()), torch.cuda.get_device_name())
PYEOF
W=$(ls "$Q"/wheels/flash_attn-2.8.3.post1-cp312-*.whl 2>/dev/null | head -1 || true)
if [ -z "$W" ]; then
  T=$("$PY" -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")/nvidia/cu13
  export CUDA_HOME=$T PATH=$T/bin:$(dirname "$TRAIN_CC"):$PATH CC=$TRAIN_CC CXX=$TRAIN_CXX
  # 9.0 = H100 / H800; another card: its own number (e.g. 8.0 for A100) in both
  export TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-9.0} FLASH_ATTN_CUDA_ARCHS=${FLASH_ATTN_CUDA_ARCHS:-90}
  export FLASH_ATTENTION_FORCE_BUILD=TRUE MAX_JOBS=${MAX_JOBS:-10} NVCC_THREADS=1
  D=$(mktemp -d "$Q/wheels/build.XXXX"); trap 'rm -rf "$D"' EXIT
  tar xzf "$(ls "$Q"/wheels/src/flash_attn-2.8.3*.tar.gz | head -1)" -C "$D" --strip-components=1
  (cd "$D" && "$PY" setup.py -q bdist_wheel --dist-dir "$Q/wheels")
  W=$(ls "$Q"/wheels/flash_attn-2.8.3.post1-cp312-*.whl | head -1)
fi
"$Q/tools/uv-0.12.24/bin/uv" pip install --python "$PY" --no-deps "$W"
"$PY" -B - <<'PYEOF'
import importlib
for n in ["torch", "transformers", "vllm", "verl", "pear", "fla", "flashinfer", "ray", "tensordict", "transfer_queue", "peft",
          "accelerate", "qwen_vl_utils", "scipy", "llamafactory", "trl", "flash_attn"]:
    m = importlib.import_module(n); print(f"  {n:16s} {getattr(m, '__version__', '?')}")
PYEOF
