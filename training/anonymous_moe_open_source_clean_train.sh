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

exec "${ROOT}/flame/scripts/train_anonymous_moe_open_source_d004_formal_v1_runtime.sh" \
  --paths-config "${PATHS_CONFIG}" \
  --run-config "${RUN_CONFIG}"
