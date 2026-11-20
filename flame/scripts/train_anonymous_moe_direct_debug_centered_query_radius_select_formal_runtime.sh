#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# The common launcher selects the GGLR trainer from the configured model.
exec "${SCRIPT_DIR}/train_anonymous_moe_open_source_d004_formal_v1_runtime.sh" "$@"
