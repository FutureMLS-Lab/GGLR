#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "${SCRIPT_DIR}/validate_charlie_moe_pure_data.sh" \
  "${SCRIPT_DIR}/../configs/charlie_moe_pure_validation/metric_suite_charlie_moe_gglr_1p7b_no_geometry_uninterrupted_20261008_seed42_k8s.yaml"
