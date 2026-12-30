#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${ROOT}/.venv/bin/python"
export PYTHONPATH="${ROOT}/robocasa${PYTHONPATH:+:$PYTHONPATH}"
export ROBOCASA_DATASET_BASE_PATH="${ROBOCASA_DATASET_BASE_PATH:-${ROOT}/datasets}"
unset MUJOCO_GL || true

if [[ ! -x "${PY}" ]]; then
  echo "RoboCasa365 venv is missing: ${PY}" >&2
  echo "Run: bash ${ROOT}/setup_robocasa365.sh" >&2
  exit 2
fi

usage() {
  cat <<'EOF'
Usage:
  download_robocasa365.sh --assets all|tex|tex_generative|fixtures_lw|objs_objaverse|objs_aigen|objs_lw
  download_robocasa365.sh --datasets all
  download_robocasa365.sh --datasets target [--tasks TaskA TaskB ...]
  download_robocasa365.sh --datasets pretrain [--tasks TaskA TaskB ...]
  download_robocasa365.sh --datasets target-human [--tasks TaskA TaskB ...]
  download_robocasa365.sh --datasets pretrain-human [--tasks TaskA TaskB ...]
  download_robocasa365.sh --datasets pretrain-mimicgen [--tasks TaskA TaskB ...]
EOF
}

download_asset() {
  local name="$1"
  local url folder
  # Importing RoboCasa emits optional-dependency warnings on stdout on this
  # headless install. Keep only the two structured lines written below so
  # those warnings cannot become part of the curl URL.
  url="$("${PY}" - <<PY | tail -n 2
from robocasa.scripts.download_kitchen_assets import DOWNLOAD_ASSET_REGISTRY
print(DOWNLOAD_ASSET_REGISTRY["${name}"]["url"])
print(DOWNLOAD_ASSET_REGISTRY["${name}"]["folder"])
PY
)"
  folder="${url##*$'\n'}"
  url="${url%%$'\n'*}"
  local zip_path
  zip_path="$(dirname "${folder}")/$(basename "${folder}").zip"
  mkdir -p "$(dirname "${zip_path}")"
  echo "Downloading ${name} from ${url}"
  echo "Saving to ${zip_path}"
  # Box frequently closes these multi-hundred-MB streams with curl error 18.
  # `--retry` does not cover that error, so invoke curl again explicitly; each
  # attempt resumes from the partially written file. The cap avoids an
  # unbounded loop on a persistent configuration or authentication failure.
  local attempt=1
  local max_attempts=500
  while true; do
    curl_noproxy=()
    if [[ "${ROBOCASA_CURL_NOPROXY:-0}" == "1" ]]; then
      curl_noproxy=(--noproxy '*')
    fi
    if curl -L "${curl_noproxy[@]}" --retry 20 --retry-delay 5 \
      -C - --connect-timeout 120 \
      -o "${zip_path}" "${url}"; then
      if "${PY}" -c "import zipfile,sys; sys.exit(0 if zipfile.is_zipfile(sys.argv[1]) else 1)" "${zip_path}"; then
        break
      fi
      echo "Download reported success but ${zip_path} is not a valid zip" >&2
    fi
    if (( attempt >= max_attempts )); then
      echo "Failed to download ${name} after ${max_attempts} resumable attempts" >&2
      return 1
    fi
    ((attempt++))
    echo "Transfer interrupted; resuming ${name} (attempt ${attempt}/${max_attempts})" >&2
    sleep 2
  done
  echo "Extracting ${zip_path}"
  "${PY}" -m zipfile -e "${zip_path}" "$(dirname "${folder}")"
  rm -f "${zip_path}"
  echo "Done: ${folder}"
}

kind=""
tasks=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --assets) kind="assets:${2:?missing asset type}"; shift 2 ;;
    --datasets) kind="datasets:${2:?missing dataset group}"; shift 2 ;;
    --tasks)
      shift
      while [[ $# -gt 0 && "$1" != --* ]]; do tasks+=("$1"); shift; done
      ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

[[ -n "${kind}" ]] || { usage >&2; exit 2; }

case "${kind}" in
  assets:all)
    for name in tex tex_generative fixtures_lw objs_objaverse objs_aigen objs_lw; do
      download_asset "${name}"
    done
    ;;
  assets:*)
    download_asset "${kind#assets:}"
    ;;
  datasets:all)
    args=(--group all)
    [[ ${#tasks[@]} -eq 0 ]] || args+=(--tasks "${tasks[@]}")
    "${PY}" "${ROOT}/download_datasets_curl.py" "${args[@]}"
    ;;
  datasets:target-human|datasets:pretrain-human|datasets:pretrain-mimicgen|datasets:target|datasets:pretrain)
    group="${kind#datasets:}"
    args=(--group "${group}")
    [[ ${#tasks[@]} -eq 0 ]] || args+=(--tasks "${tasks[@]}")
    "${PY}" "${ROOT}/download_datasets_curl.py" "${args[@]}"
    ;;
  *)
    echo "Unsupported group: ${kind}" >&2
    exit 2
    ;;
esac
