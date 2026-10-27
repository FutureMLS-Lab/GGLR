#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PATHS_CONFIG=""
RUN_CONFIG=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --paths-config) PATHS_CONFIG="${2:-}"; shift 2 ;;
    --run-config) RUN_CONFIG="${2:-}"; shift 2 ;;
    -h|--help)
      printf '%s\n' 'Usage: train.sh --paths-config PATHS.yaml --run-config RUN.yaml'
      exit 0
      ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "${PATHS_CONFIG}" || -z "${RUN_CONFIG}" ]]; then
  echo '--paths-config and --run-config are required persistent config paths' >&2
  exit 2
fi

# Resolve public arguments from the caller's directory before entering flame.
PATHS_CONFIG="$("${PYTHON_FOR_PATHS:-python3}" -c 'import pathlib,sys; print(pathlib.Path(sys.argv[1]).resolve())' "${PATHS_CONFIG}")"
RUN_CONFIG="$("${PYTHON_FOR_PATHS:-python3}" -c 'import pathlib,sys; print(pathlib.Path(sys.argv[1]).resolve())' "${RUN_CONFIG}")"
eval "$("${PYTHON_FOR_PATHS:-python3}" "${ROOT}/flame/scripts/charlie_moe_gglr_scaling_ablation_v1_checkpoint_k8s.py" shell "${RUN_CONFIG}")"
ENTRY="${FORMAL_V3_LAUNCHER}"

exec bash "${ROOT}/flame/scripts/${ENTRY}" \
  --paths-config "${PATHS_CONFIG}" \
  --run-config "${RUN_CONFIG}"
