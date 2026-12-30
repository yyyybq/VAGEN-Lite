#!/bin/bash
# The environment of the 3DGS render service (and of the demo generator), at $B/.conda/envs/vagen-lite: Python 3.12.13,
# gcc 14.3, CUDA 12.8 compiler, torch 2.8.0+cu128, gsplat 1.5.3.  freeze_vagen_lite.txt / conda_vagen-lite.txt are the
# full lists of the old machine; only what the service, the generator and the launch checks import is installed here.
#   bash migration/env/install_render_env.sh         needs conda; the last step needs a GPU
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
. "${VAGEN_ENV:-$here/../../../env.sh}"
E=$B/.conda/envs/vagen-lite
[ -x "$E/bin/nvcc" ] || ${CONDA:-conda} create -y -p "$E" -c conda-forge --override-channels \
  python=3.12.13 pip gcc_linux-64=14.3.0 gxx_linux-64=14.3.0 binutils_linux-64=2.44 sysroot_linux-64=2.28 \
  cuda-nvcc=12.8.93 cuda-cudart-dev=12.8.90 cuda-driver-dev=12.8.90 libxcrypt
PY=$E/bin/python
"$PY" -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0 torchvision==0.23.0
"$PY" -m pip install $(grep -iE '^(numpy|plyfile|fastapi|uvicorn|pillow|nvidia-curand-cu12|ninja|jaxtyping|pyyaml|scipy|requests|transformers|omegaconf|gymnasium|scikit-image|rich|einops|safetensors|pydantic|starlette|huggingface-hub|tokenizers|tqdm|matplotlib|pytest|shapely|pandas|opencv-python[a-z-]*)==' "$here/freeze_vagen_lite.txt")
"$PY" -m pip install --no-build-isolation --no-deps gsplat==1.5.3
"$PY" -c "import torch, gsplat, plyfile, fastapi, uvicorn, PIL, yaml, numpy; print('imports ok, torch', torch.__version__)"

# gsplat's CUDA kernels: compiled here; a copy of the old machine's build at $C, if you brought one, is tried first
C=$B/gsplat_cuda_validated_20261007
export CC=$E/bin/x86_64-conda-linux-gnu-gcc CXX=$E/bin/x86_64-conda-linux-gnu-g++ CUDA_HOME=$E TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-9.0}
W=$E/lib/python3.12/site-packages/nvidia/curand
export PATH=$E/bin:$PATH CPATH=$W/include:$E/targets/x86_64-linux/include LIBRARY_PATH=$W/lib:$E/targets/x86_64-linux/lib
export LD_LIBRARY_PATH=$W/lib:$E/lib:$E/targets/x86_64-linux/lib:${LD_LIBRARY_PATH:-}
draw='
import torch, gsplat
from gsplat import rasterization
n = 200; g = torch.Generator().manual_seed(0); d = "cuda"
m = torch.rand(n, 3, generator=g).to(d) * 2 - 1; m[:, 2] += 4
q = torch.nn.functional.normalize(torch.rand(n, 4, generator=g).to(d), dim=-1)
k = torch.tensor([[[100., 0, 64], [0, 100., 48], [0, 0, 1]]], device=d)
out, _, _ = rasterization(m, q, torch.full((n, 3), .1, device=d), torch.full((n,), .9, device=d), torch.rand(n, 3, generator=g).to(d), torch.eye(4, device=d)[None], k, 128, 96)
assert out.shape == (1, 96, 128, 3) and out.sum() > 0; print("gsplat draws ok")'
T=$(mktemp -d "$B/gsplat_try.XXXX"); trap 'rm -rf "$T"' EXIT
[ -d "$C" ] && cp -a "$C" "$T/gsplat_cuda"
if ! TORCH_EXTENSIONS_DIR=$T "$PY" -c "$draw"; then
  echo "compiling gsplat's kernels (some minutes)"
  rm -rf "$T/gsplat_cuda"
  TORCH_EXTENSIONS_DIR=$T "$PY" -c "$draw"
  [ -d "$C" ] && mv "$C" "$C.old_machine"
fi
[ -d "$C" ] || cp -a "$T/gsplat_cuda" "$C"
echo "render environment ready: $E, kernels $C"
