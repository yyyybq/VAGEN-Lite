#!/usr/bin/env bash
set -euo pipefail

ROBOCASA365_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export ROBOCASA365_ROOT
export ROBOCASA_ROOT="${ROBOCASA365_ROOT}/robocasa"
export ROBOCASA_DATASET_BASE_PATH="${ROBOCASA_DATASET_BASE_PATH:-${ROBOCASA365_ROOT}/datasets}"
# System GLVND is missing libEGL.so.1. A user-local copy lives under .gl/,
# and this node now ships a real libEGL_nvidia.so.595.71.05 ICD.
_GL_LIB="${ROBOCASA365_ROOT}/.gl/usr/lib/x86_64-linux-gnu"
if [[ -s "${_GL_LIB}/libEGL.so.1" ]]; then
  export LD_LIBRARY_PATH="${_GL_LIB}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi
if [[ -z "${MUJOCO_GL:-}" ]]; then
  if [[ -s "${_GL_LIB}/libEGL.so.1" && -s /usr/lib/x86_64-linux-gnu/libEGL_nvidia.so.0 ]]; then
    export MUJOCO_GL=egl
  fi
fi
export PYTHONPATH="${ROBOCASA_ROOT}:${PYTHONPATH:-}"
export PATH="${ROBOCASA365_ROOT}/.venv/bin:${PATH}"

if [[ ! -x "${ROBOCASA365_ROOT}/.venv/bin/python" ]]; then
  echo "RoboCasa365 venv is missing: ${ROBOCASA365_ROOT}/.venv" >&2
  echo "Run: bash ${ROBOCASA365_ROOT}/setup_robocasa365.sh" >&2
  return 1 2>/dev/null || exit 1
fi

if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then
  return 0
fi

exec "${ROBOCASA365_ROOT}/.venv/bin/python" "$@"
