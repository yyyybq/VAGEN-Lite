#!/bin/bash
# gcc 12.4 (conda-forge) at $B/.conda/envs/probe-spatial, the place the job script looks for it: Triton's kernels and
# flash-attn are compiled with it.  On the old machine this environment held more; only gcc / g++ were used from it.
#   bash migration/env/install_compilers.sh          needs conda (or mamba: CONDA=mamba)
set -euo pipefail
. "${VAGEN_ENV:-$(cd "$(dirname "$0")/../../.." && pwd)/env.sh}"
E=$B/.conda/envs/probe-spatial
[ -x "$E/bin/x86_64-conda-linux-gnu-g++" ] || ${CONDA:-conda} create -y -p "$E" -c conda-forge --override-channels \
  python=3.11.15 gcc_linux-64=12.4.0 gxx_linux-64=12.4.0 sysroot_linux-64=2.28
"$E/bin/x86_64-conda-linux-gnu-g++" --version | head -1
