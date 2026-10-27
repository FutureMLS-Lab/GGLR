#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_FILE="${SCRIPT_DIR}/../configs/anonymous_moe_open_source_d004_h100_validation/metric_suite_anonymous_moe_centered_query_radius_full_runtime.yaml"
export FORMAL_V3_VALIDATION_SUITE_CONFIG="${CONFIG_FILE}"
eval "$(python3 - "${CONFIG_FILE}" <<'PY'
import shlex
import sys

import yaml

config = yaml.safe_load(open(sys.argv[1], encoding="utf-8"))
launcher = config["launcher"]
selected_run = config["selected_run"]
wandb = config["wandb"]
values = {
    "METHOD": selected_run["method"],
    "CHECKPOINT": selected_run["checkpoint_path"],
    "RUN_IDENTITY": selected_run["run_identity"],
    "FLAME_ROOT": launcher["flame_root"],
    "FLA_SOURCE_PATH": launcher["fla_source_path"],
    "PYTHON_BIN": launcher["python_bin"],
    "METRIC_OUTPUT_ROOT": launcher["metric_output_root"],
    "CUDA_VISIBLE_DEVICES": launcher["visible_devices"],
    "GPU_COUNT": launcher["gpu_count"],
    "MASTER_PORT": launcher["master_port"],
    "BATCH_SIZE": launcher["per_gpu_batch_size"],
    "VALIDATION_TOKENS": launcher["validation_tokens"],
    "TRAINING_STEPS": launcher["training_steps"],
    "NUM_WORKERS": launcher["num_workers"],
    "DATASET_ROOT": config["dataset_root"],
    "TRAINING_MANIFEST": config["training_manifest"],
    "VALIDATION_MANIFEST": config["validation_manifest"],
    "TOKENIZER_PATH": config["tokenizer_path"],
    "SEQ_LEN": config["seq_len"],
    "VALIDATION_SEED": config["validation_seed"],
    "WANDB_MODE": wandb["mode"],
    "WANDB_ENTITY": wandb["entity"],
    "WANDB_PROJECT": wandb["project"],
    "WANDB_GROUP": wandb["group"],
    "WANDB_JOB_TYPE": wandb["job_type"],
}
for name, value in values.items():
    print(f"{name}={shlex.quote(str(value))}")
PY
)"

PACKAGE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
if [[ "${FLAME_ROOT}" == /* ]]; then
  CONFIG_ROOT="${FLAME_ROOT}"
else
  CONFIG_ROOT="${PACKAGE_ROOT}/${FLAME_ROOT}"
fi
FLAME_ROOT="${CONFIG_ROOT}/flame"
if [[ "${FLA_SOURCE_PATH}" != /* ]]; then
  FLA_SOURCE_PATH="${CONFIG_ROOT}/${FLA_SOURCE_PATH}"
fi
export FLAME_ROOT FLA_SOURCE_PATH
export PYTHONPATH="${FLAME_ROOT}:${FLA_SOURCE_PATH}"
export CUBLAS_WORKSPACE_CONFIG=":4096:8"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
MODEL_CONFIG="$("${PYTHON_BIN}" - "${METHOD}" <<'PY'
import sys
from flame.train_charlie_moe_pure_validation_runtime import configure_reused_collectors
from flame.train_anonymous_moe_open_source_resume_validation_v1_checkpoint_metrics import load_suite_contract
configure_reused_collectors()
print(load_suite_contract()["method_contracts"][sys.argv[1]]["model_config"])
PY
)"

export FORMAL_V3_CHECKPOINT_METRIC_METHOD="${METHOD}"
export ANONYMOUS_MOE_OSRV1_VALIDATION_CHECKPOINT_PATH="${CHECKPOINT}"
export WANDB_MODE
export WANDB_ENTITY
export WANDB_PROJECT
export WANDB_GROUP
export WANDB_JOB_TYPE
export WANDB_NAME="${RUN_IDENTITY}"
export WANDB_RUN_ID="anonymous-moe-val-${METHOD}-${RUN_IDENTITY##*--attempt-}"
export METRIC_OUTPUT_ROOT
export PYTHONDONTWRITEBYTECODE=1

cd "${CONFIG_ROOT}"
"${PYTHON_BIN}" -m torch.distributed.run \
  --nnodes=1 --nproc_per_node="${GPU_COUNT}" \
  --rdzv_backend=c10d --rdzv_endpoint="localhost:${MASTER_PORT}" \
  -m flame.train_charlie_moe_pure_validation_runtime \
  --job.config_file "${FLAME_ROOT}/flame/models/fla.toml" \
  --comm.init_timeout_seconds 1800 \
  --job.dump_folder "${METRIC_OUTPUT_ROOT}/${RUN_IDENTITY}" \
  --model.config "${FLAME_ROOT}/${MODEL_CONFIG}" \
  --model.tokenizer_path "${TOKENIZER_PATH}" \
  --training.deterministic \
  --training.dataset "${DATASET_ROOT}" \
  --training.data_files "${TRAINING_MANIFEST}" \
  --training.canonical_global_token_stream \
  --no-training.canonical_global_token_stream_shuffle \
  --training.batch_size "${BATCH_SIZE}" \
  --training.seq_len "${SEQ_LEN}" --training.context_len "${SEQ_LEN}" \
  --training.steps "${TRAINING_STEPS}" --training.num_workers "${NUM_WORKERS}" \
  --validation.only --validation.enabled \
  --validation.dataset "${DATASET_ROOT}" \
  --validation.data_files "${VALIDATION_MANIFEST}" \
  --validation.tokens "${VALIDATION_TOKENS}" \
  --validation.batch_size "${BATCH_SIZE}" \
  --validation.seq_len "${SEQ_LEN}" --validation.seed "${VALIDATION_SEED}" \
  --checkpoint.initial_load_path "${CHECKPOINT}" \
  --checkpoint.no_initial_load_model_weights_only \
  --checkpoint.exclude_from_loading optimizer,lr_scheduler,dataloader
