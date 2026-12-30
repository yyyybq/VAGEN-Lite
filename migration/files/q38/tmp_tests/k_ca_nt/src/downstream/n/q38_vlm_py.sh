#!/usr/bin/env bash
# q38 k_nt copy (2026-11-27): the near-transfer jobs' N_VLM_PY for the q38 starts (Qwen3.5-27B): runs the q38 env's
# Python (/mnt/umm/users/yinbaiqiao/q38/envs/verl/bin/python, transformers 5.10.4, torch cu130) with the environment
# that the q38 job script sets for it (VAGEN-Lite-q38-p2 examples/train/active_spatial/sco_interiorgs_v10_train.sh,
# use_train_env, lines 132-215), so that only the model side gets it and the simulator keeps the 8B runs' environment:
#   - CUDA_HOME: the env's own CUDA 13 toolkit (site-packages/nvidia/cu13); Q38_CUDA_HOME overrides it;
#   - NVIDIA's CUDA 13.0 forward-compatibility libraries first on LD_LIBRARY_PATH when the node's driver
#     (nvidia-smi) is older than 580 (h800 / zoetrope 550.90.07: torch cu130 sees no GPU without them);
#     Q38_CUDA_COMPAT=auto (default) / 1 / 0, Q38_CUDA_COMPAT_DIR as there;
#   - an unversioned libcuda.so for Triton's / FlashInfer's JIT link, on LIBRARY_PATH and as TRITON_LIBCUDA_PATH;
#   - CC / CXX: conda-forge gcc 12.4 of the probe-spatial env (fla's Triton kernels of Qwen3.5's linear attention
#     need a C compiler; the job image has none); Q38_CC / Q38_CXX override;
#   - PATH: the toolkit's bin and the env's bin first.
# One line on stderr says what was set (stdout stays the Python's: run_nm.sh reads nm_starts.py val-env from it).
set -uo pipefail
ENV_ROOT=${Q38_ENV_ROOT:-/mnt/umm/users/yinbaiqiao/q38/envs/verl}
BASE_LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-} BASE_LIBRARY_PATH=${LIBRARY_PATH:-}
cuda_home=${Q38_CUDA_HOME:-}
if [[ -z ${cuda_home} ]]; then
  cuda_home=$(ls -d "${ENV_ROOT}"/lib/python3*/site-packages/nvidia/cu13 2>/dev/null | head -n 1 || true)
fi
[[ -x ${cuda_home}/bin/nvcc ]] || echo "[q38_vlm_py] warning: no nvcc in '${cuda_home}' (Q38_CUDA_HOME); a JIT build will fail" >&2
cbin=/mnt/umm/users/yinbaiqiao/.conda/envs/probe-spatial/bin
cc=${Q38_CC:-${cbin}/x86_64-conda-linux-gnu-gcc} cxx=${Q38_CXX:-${cbin}/x86_64-conda-linux-gnu-g++}
[[ -x ${cc} && -x ${cxx} ]] || echo "[q38_vlm_py] warning: no C / C++ compiler at '${cc}' / '${cxx}'; Triton's kernels will fail" >&2
compat=${Q38_CUDA_COMPAT:-auto} compat_below=580
compat_dir=${Q38_CUDA_COMPAT_DIR:-/mnt/umm/users/yinbaiqiao/q38/envs/cuda-compat/13-0/usr/local/cuda-13.0/compat}
driver=
if [[ ${compat} == auto ]]; then
  driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -n 1 || true)
  compat=0
  if [[ ${driver%%.*} =~ ^[0-9]+$ ]]; then
    if (( ${driver%%.*} < compat_below )); then compat=1; fi
  else
    echo "[q38_vlm_py] warning: no driver version from nvidia-smi; the CUDA 13 compatibility libraries are not added" >&2
  fi
fi
ld=${BASE_LD_LIBRARY_PATH} link_dir=
if [[ ${compat} == 1 ]]; then
  if [[ ! -e ${compat_dir}/libcuda.so.1 ]]; then
    echo "[q38_vlm_py] the CUDA 13 compatibility libraries are needed but ${compat_dir} has no libcuda.so.1" >&2
    exit 1
  fi
  ld=${compat_dir}${ld:+:${ld}}
  link_dir=${compat_dir}
else
  link_dir=${TMPDIR:-/tmp}/q38_cuda_link_$(id -u)  # one per user and node, reused (not one per call)
  mkdir -p "${link_dir}"
  for cand in /usr/lib/x86_64-linux-gnu/libcuda.so /lib/x86_64-linux-gnu/libcuda.so /usr/lib64/libcuda.so \
      /usr/local/nvidia/lib64/libcuda.so /usr/lib/x86_64-linux-gnu/libcuda.so.1 /lib/x86_64-linux-gnu/libcuda.so.1 \
      /usr/lib64/libcuda.so.1 /usr/local/nvidia/lib64/libcuda.so.1; do
    if [[ -e ${cand} ]]; then
      ln -sfn "${cand}" "${link_dir}/libcuda.so"
      ln -sfn "${cand}" "${link_dir}/libcuda.so.1"
      break
    fi
  done
  if [[ ! -e ${link_dir}/libcuda.so ]]; then
    rmdir "${link_dir}" 2>/dev/null || true
    link_dir=
  fi
fi
export CUDA_HOME=${cuda_home} CC=${cc} CXX=${cxx}
export PATH="${cuda_home:+${cuda_home}/bin:}${ENV_ROOT}/bin:${PATH}"
if [[ -n ${ld} ]]; then export LD_LIBRARY_PATH=${ld}; else unset LD_LIBRARY_PATH; fi
if [[ -n ${link_dir} ]]; then
  export LIBRARY_PATH="${link_dir}${BASE_LIBRARY_PATH:+:${BASE_LIBRARY_PATH}}" TRITON_LIBCUDA_PATH=${link_dir}
elif [[ -n ${BASE_LIBRARY_PATH} ]]; then
  export LIBRARY_PATH=${BASE_LIBRARY_PATH}
else
  unset LIBRARY_PATH
fi
echo "[q38_vlm_py] driver=${driver:-n/a} compat=${compat} CUDA_HOME=${CUDA_HOME} CC=${CC}" \
  "LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-} TRITON_LIBCUDA_PATH=${TRITON_LIBCUDA_PATH:-}" >&2
exec "${ENV_ROOT}/bin/python" "$@"
