#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOCAL_FLAME_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PATHS_YAML="${PATHS_YAML:-configs/paths.example.yaml}"
RUN_YAML=""
DRY_RUN=0
# This family launcher runs training/smoke; checkpoint evaluation has its own entry.
unset LR_TOTAL_STEPS_OVERRIDE LR_DECAY_RATIO_OVERRIDE

while [[ $# -gt 0 ]]; do
  case "$1" in
    --paths-config)
      if [[ $# -lt 2 || -z "$2" ]]; then
        echo "--paths-config requires a path YAML file" >&2
        exit 2
      fi
      PATHS_YAML="$2"
      shift 2
      ;;
    --paths-config=*)
      PATHS_YAML="${1#*=}"
      if [[ -z "${PATHS_YAML}" ]]; then
        echo "--paths-config requires a path YAML file" >&2
        exit 2
      fi
      shift
      ;;
    --run-config)
      if [[ $# -lt 2 || -z "$2" ]]; then
        echo "--run-config requires a run YAML file" >&2
        exit 2
      fi
      RUN_YAML="$2"
      shift 2
      ;;
    --run-config=*)
      RUN_YAML="${1#*=}"
      if [[ -z "${RUN_YAML}" ]]; then
        echo "--run-config requires a run YAML file" >&2
        exit 2
      fi
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

if [[ -z "${RUN_YAML}" ]]; then
  echo "--run-config is required" >&2
  exit 2
fi

if [[ "${RUN_YAML}" != /* ]]; then
  RUN_YAML="${LOCAL_FLAME_DIR}/${RUN_YAML}"
fi
if [[ ! -f "${RUN_YAML}" ]]; then
  echo "Formal V3 run YAML does not exist: ${RUN_YAML}" >&2
  exit 2
fi
if [[ "${PATHS_YAML}" == /* ]]; then
  PATHS_YAML_PATH="${PATHS_YAML}"
else
  PATHS_YAML_PATH="${LOCAL_FLAME_DIR}/${PATHS_YAML}"
fi

eval "$("${PYTHON_FOR_PATHS:-python3}" "${SCRIPT_DIR}/path_yaml_exports.py" shell "${PATHS_YAML_PATH}")"
unset I002_DETERMINISTIC_RESUME_GLOBAL_SEQUENCE_INDEX I002_DETERMINISTIC_SEQUENCE_SEEK_INDEX_PATH
unset FORMAL_V3_OBSERVATION_STEPS
eval "$("${PYTHON_FOR_PATHS:-python3}" "${SCRIPT_DIR}/charlie_moe_gglr_scaling_ablation_v1_checkpoint_k8s.py" shell "${RUN_YAML}")"
SEED="${FORMAL_V3_SEED}"

# Resource overrides select the measured 2/4-GPU layout without copying runs.
FORMAL_V3_GPU_COUNT="${NGPU:-${FORMAL_V3_GPU_COUNT}}"
FORMAL_V3_PER_GPU_BATCH_SIZE="${BATCH_SIZE:-${FORMAL_V3_PER_GPU_BATCH_SIZE}}"
FORMAL_V3_GRADIENT_ACCUMULATION_STEPS="${GRAD_ACCUM:-${FORMAL_V3_GRADIENT_ACCUMULATION_STEPS}}"
if [[ "${FORMAL_V3_EXECUTION_MODE}" != "formal" ]]; then
  FORMAL_V3_OPTIMIZER_STEPS="${TOTAL_STEPS:-${FORMAL_V3_OPTIMIZER_STEPS}}"
  if [[ -n "${RUN_VARIANT:-}" ]]; then
    FORMAL_V3_EXPERIMENT_IDENTITY="${FORMAL_V3_EXPERIMENT_IDENTITY%-seed*}-${RUN_VARIANT}-seed${SEED}"
    for identity_field in OUTPUT_LEAF LOG_BASENAME METRICS_BASENAME CHECKPOINT_LEAF MANIFEST_BASENAME WANDB_DIR_LEAF WANDB_DISPLAY_NAME; do
      printf -v "FORMAL_V3_${identity_field}" '%s' "${FORMAL_V3_EXPERIMENT_IDENTITY}"
    done
    FORMAL_V3_WANDB_CONFIGURED_RUN_ID="${FORMAL_V3_WANDB_CONFIGURED_RUN_ID}-${RUN_VARIANT}"
    FORMAL_V3_WANDB_JOB_TYPE="${FORMAL_V3_WANDB_JOB_TYPE}-${RUN_VARIANT}"
  fi
fi

if [[ "${FORMAL_V3_DATASET_PATH}" != "${WORKFLOW_DATASET_ROOT}" ]]; then
  echo "Formal V3 dataset_path must equal WORKFLOW_DATASET_ROOT, got ${FORMAL_V3_DATASET_PATH}" >&2
  exit 2
fi
MODEL_CONFIG_PATH="$("${PYTHON_FOR_PATHS:-python3}" -c 'import pathlib,sys; print((pathlib.Path(sys.argv[1]) / sys.argv[2]).resolve())' "${LOCAL_FLAME_DIR}" "${FORMAL_V3_MODEL_CONFIG}")"
FORMAL_V3_MODEL_CONFIG="${MODEL_CONFIG_PATH}"
if [[ ! -f "${MODEL_CONFIG_PATH}" ]]; then
  echo "Formal V3 model config does not exist: ${FORMAL_V3_MODEL_CONFIG}" >&2
  exit 2
fi


if [[ ! "${FORMAL_V3_GPU_COUNT}" =~ ^[1-9][0-9]*$ ]]; then
  echo "Formal V3 gpu_count must be a positive integer, got ${FORMAL_V3_GPU_COUNT}" >&2
  exit 2
fi
export NGPU="${FORMAL_V3_GPU_COUNT}"
export BATCH_SIZE="${FORMAL_V3_PER_GPU_BATCH_SIZE}"
export GRAD_ACCUM="${FORMAL_V3_GRADIENT_ACCUMULATION_STEPS}"
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "CUDA_VISIBLE_DEVICES must be supplied by the scheduler with exactly ${FORMAL_V3_GPU_COUNT} devices" >&2
  exit 2
fi
IFS=',' read -r -a SCHEDULER_GPUS <<< "${CUDA_VISIBLE_DEVICES}"
if [[ "${#SCHEDULER_GPUS[@]}" -ne "${FORMAL_V3_GPU_COUNT}" ]]; then
  echo "CUDA_VISIBLE_DEVICES must contain exactly ${FORMAL_V3_GPU_COUNT} devices, got ${CUDA_VISIBLE_DEVICES}" >&2
  exit 2
fi
for scheduler_gpu in "${SCHEDULER_GPUS[@]}"; do
  if [[ -z "${scheduler_gpu//[[:space:]]/}" ]]; then
    echo "CUDA_VISIBLE_DEVICES must contain only nonempty devices, got ${CUDA_VISIBLE_DEVICES}" >&2
    exit 2
  fi
done
export MASTER_PORT="${MASTER_PORT:-29529}"

export SEQ_LEN="${SEQ_LEN:-4096}"
if [[ "${SEQ_LEN}" != "4096" ]]; then
  echo "Formal-v1 path must use SEQ_LEN=4096, got ${SEQ_LEN}" >&2
  exit 2
fi

if [[ -z "${CANONICAL_DATA_FILES:-}" && -n "${CANONICAL_DATA_FILES_PATH:-}" ]]; then
  CANONICAL_DATA_FILES="${CANONICAL_DATA_FILES_PATH}"
fi
if [[ -z "${VALIDATION_DATA_FILES:-}" && -n "${VALIDATION_DATA_FILES_PATH:-}" ]]; then
  VALIDATION_DATA_FILES="${VALIDATION_DATA_FILES_PATH}"
fi
if [[ -z "${CANONICAL_DATA_FILES:-}" ]]; then
  CANONICAL_DATA_FILES="${WORKFLOW_DATASET_ROOT%/}/training_files.txt"
fi
if [[ -z "${VALIDATION_DATA_FILES:-}" ]]; then
  VALIDATION_DATA_FILES="${WORKFLOW_DATASET_ROOT%/}/validation_files.txt"
fi
if [[ -z "${CANONICAL_DATA_FILES:-}" ]]; then
  echo "CANONICAL_DATA_FILES must be set explicitly from D004 training_files.txt" >&2
  exit 2
fi
if [[ -z "${VALIDATION_DATA_FILES:-}" ]]; then
  echo "VALIDATION_DATA_FILES must be set explicitly from D004 validation_files.txt" >&2
  exit 2
fi

export TOTAL_STEPS="${FORMAL_V3_OPTIMIZER_STEPS}"
export CHECKPOINT_INTERVAL="${FORMAL_V3_CHECKPOINT_INTERVAL}"
export CHECKPOINT_LOAD_STEP="${CHECKPOINT_LOAD_STEP:--1}"
RESUME_CHECKPOINT_ARGS=()
if [[ -n "${I002_DETERMINISTIC_RESUME_GLOBAL_SEQUENCE_INDEX:-}" && -n "${I002_DETERMINISTIC_SEQUENCE_SEEK_INDEX_PATH:-}" ]]; then
  RESUME_CHECKPOINT_ARGS=(--checkpoint.exclude_from_loading dataloader)
fi

EXPERIMENT_OUTPUT_BASE="${WORKFLOW_EXPERIMENT_OUTPUT_ROOT%/}"
LOG_BASE="${WORKFLOW_LOG_ROOT%/}"
METRIC_OUTPUT_BASE="${WORKFLOW_METRIC_OUTPUT_ROOT%/}"
WANDB_BASE="${WANDB_DIR%/}"
WORKFLOW_EXPERIMENT_OUTPUT_ROOT="${EXPERIMENT_OUTPUT_BASE}/${FORMAL_V3_OUTPUT_LEAF}"
WORKFLOW_OUTPUT_WEIGHT_ROOT="${WORKFLOW_EXPERIMENT_OUTPUT_ROOT}/${FORMAL_V3_CHECKPOINT_LEAF}"
WORKFLOW_LOG_ROOT="${LOG_BASE}/${FORMAL_V3_LOG_BASENAME}"
WORKFLOW_METRIC_OUTPUT_ROOT="${METRIC_OUTPUT_BASE}/${FORMAL_V3_METRICS_BASENAME}"
WANDB_DIR="${WANDB_BASE}/${FORMAL_V3_WANDB_DIR_LEAF}"
export WORKFLOW_EXPERIMENT_OUTPUT_ROOT WORKFLOW_OUTPUT_WEIGHT_ROOT WORKFLOW_LOG_ROOT WORKFLOW_METRIC_OUTPUT_ROOT WANDB_DIR
# Supply CHARLIE_MOE_CHECKPOINT_CODE_VERSION from the committed source record.
# It is inspection metadata only and never a training gate.
export CHARLIE_MOE_CHECKPOINT_STRUCTURE_ROOT="${EXPERIMENT_OUTPUT_BASE}/charlie-moe-gglr-scaling-ablation-v1-checkpoint-checks"


FORMAL_V3_RUN_MANIFEST_PATH="${WORKFLOW_METRIC_OUTPUT_ROOT}/${FORMAL_V3_MANIFEST_BASENAME}.json"
export FORMAL_V3_RUN_MANIFEST_PATH

REMOTE_FLAME_DIR="${WORKFLOW_REMOTE_PROJECT_ROOT}/flame"
PYTHON_BIN="${WORKFLOW_PYTHON_ENV_PATH}/bin/python"
JOB_CONFIG_REL="${JOB_CONFIG_REL:-flame/models/charlie_moe_gglr_scaling_ablation_v1_1p7b_reproduction_k8s.toml}"
TRAINING_DATASET="${FORMAL_V3_DATASET_PATH}"
TRAINING_DATASET_NAME=""

export PATH="${WORKFLOW_PYTHON_ENV_PATH}/bin:${PATH}"
export PYTHONPATH="${REMOTE_FLAME_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONSAFEPATH=0
export PYTHONDONTWRITEBYTECODE=1
export WANDB_MODE="${FORMAL_V3_WANDB_MODE}"
export WANDB_ENTITY="${FORMAL_V3_WANDB_ENTITY}"
export WANDB_PROJECT="${FORMAL_V3_WANDB_PROJECT}"
if [[ "${FORMAL_V3_EXECUTION_MODE}" == "formal" ]]; then
  WANDB_RUN_ID="${WANDB_RUN_ID:-${FORMAL_V3_WANDB_CONFIGURED_RUN_ID}}"
else
  WANDB_RUN_ID="${FORMAL_V3_WANDB_CONFIGURED_RUN_ID}"
fi
export WANDB_RUN_ID
export WANDB_NAME="${FORMAL_V3_WANDB_DISPLAY_NAME}"
export WANDB_GROUP="${FORMAL_V3_WANDB_GROUP}"
export WANDB_JOB_TYPE="${FORMAL_V3_WANDB_JOB_TYPE}"
export METRICS_LOG_FREQ=5
if [[ "${FORMAL_V3_EXECUTION_MODE}" == "formal" ]]; then
  export METRICS_LOG_FREQ=10
fi

if [[ "${DRY_RUN}" == "1" ]]; then
  export WANDB_MODE=offline
  export FORMAL_V3_WANDB_ONLINE_CHECK="not_run_dry_run"
elif [[ "${FORMAL_V3_EXECUTION_MODE}" == "formal" ]]; then
  if [[ "${FORMAL_V3_WANDB_MODE}" == "offline" ]]; then
    export WANDB_MODE=offline
    export FORMAL_V3_WANDB_ONLINE_CHECK=configured_offline
  elif timeout "${WANDB_VERIFY_TIMEOUT:-10}" "${PYTHON_BIN}" -m wandb login --verify >/dev/null 2>&1; then
    export WANDB_MODE=online
    export FORMAL_V3_WANDB_ONLINE_CHECK=passed
  else
    echo "WANDB online verification failed; continuing with syncable offline logging" >&2
    export WANDB_MODE=offline
    export FORMAL_V3_WANDB_ONLINE_CHECK=failed_nonfatal_offline
  fi
else
  export WANDB_MODE=offline
  export FORMAL_V3_WANDB_ONLINE_CHECK=not_applicable_nonformal_offline
fi
# W&B state must not terminate training.

OPTIMIZER_ARGS=(
  --optimizer.name AdamW
  --optimizer.eps 1e-15
  --optimizer.lr 7.13e-4
  --optimizer.weight_decay 0.1
  --optimizer.enable_muon
  --optimizer.muon_momentum 0.95
)
LR_SCHED_ARGS=(
  --lr_scheduler.warmup_steps 1000
  --lr_scheduler.lr_min 0.1
  --lr_scheduler.decay_type linear
  --lr_scheduler.decay_ratio 0.1
)
TRAINING_LOADER_ARGS=(
  --training.streaming
  --training.canonical_global_token_stream
  --no-training.canonical_global_token_stream_shuffle
)
if [[ "${REPLAY_STREAMING_DATALOADER:-false}" == "true" ]]; then
  TRAINING_LOADER_ARGS+=(--training.replay_streaming_dataloader)
fi
VALIDATION_ARGS=(
  --validation.dataset "${VALIDATION_DATASET:-${TRAINING_DATASET}}"
  --validation.dataset_name "${VALIDATION_DATASET_NAME:-${TRAINING_DATASET_NAME}}"
  --validation.dataset_split "${VALIDATION_DATASET_SPLIT:-${WORKFLOW_DATASET_SPLIT}}"
  --validation.data_files "${VALIDATION_DATA_FILES}"
  --validation.seq_len "${EFFECTIVE_VALIDATION_SEQUENCE_LENGTH:-${VALIDATION_SEQ_LEN:-${SEQ_LEN}}}"
)
if [[ "${FORMAL_V3_EXECUTION_MODE}" != "formal" ]]; then
  VALIDATION_ARGS=(
    --validation.enabled
    --validation.dataset "${VALIDATION_DATASET:-${TRAINING_DATASET}}"
    --validation.dataset_name "${VALIDATION_DATASET_NAME:-${TRAINING_DATASET_NAME}}"
    --validation.dataset_split "${VALIDATION_DATASET_SPLIT:-${WORKFLOW_DATASET_SPLIT}}"
    --validation.data_files "${VALIDATION_DATA_FILES}"
    --validation.tokens "${EFFECTIVE_VALIDATION_TARGET_TOKENS:-${VALIDATION_TOKENS:-100000000}}"
    --validation.batch_size "${EFFECTIVE_VALIDATION_BATCH_SIZE:-${VALIDATION_BATCH_SIZE:-${FORMAL_V3_PER_GPU_BATCH_SIZE}}}"
    --validation.seq_len "${EFFECTIVE_VALIDATION_SEQUENCE_LENGTH:-${VALIDATION_SEQ_LEN:-${SEQ_LEN}}}"
    --validation.num_workers "${VALIDATION_NUM_WORKERS:-0}"
  )
fi

TRAIN_MODULE="${FORMAL_V3_TRAINER_MODULE}"

TRAIN_CMD=(
  "${PYTHON_BIN}" -m torch.distributed.run
  "--nnodes=${NNODE:-1}"
  "--nproc_per_node=${FORMAL_V3_GPU_COUNT}"
  "--rdzv_backend=c10d"
  "--rdzv_endpoint=${MASTER_ADDR:-localhost}:${MASTER_PORT}"
  "--local-ranks-filter=${LOG_RANK:-0}"
  "--role=rank"
  "--tee=3"
  "--log-dir=${WORKFLOW_LOG_ROOT}/torchrun"
  -m "${TRAIN_MODULE}"
  --job.config_file "${JOB_CONFIG_REL}"
  --job.dump_folder "${WORKFLOW_EXPERIMENT_OUTPUT_ROOT}"
  --model.config "${FORMAL_V3_MODEL_CONFIG}"
  --model.tokenizer_path "${WORKFLOW_TOKENIZER_PATH}"
  --training.dataset "${FORMAL_V3_DATASET_PATH}"
  --training.dataset_name "${TRAINING_DATASET_NAME}"
  --training.dataset_split "${WORKFLOW_DATASET_SPLIT}"
  --training.data_files "${CANONICAL_DATA_FILES}"
  "${TRAINING_LOADER_ARGS[@]}"
  --training.batch_size "${FORMAL_V3_PER_GPU_BATCH_SIZE}"
  --training.seq_len "${SEQ_LEN}"
  --training.context_len "${SEQ_LEN}"
  --training.gradient_accumulation_steps "${FORMAL_V3_GRADIENT_ACCUMULATION_STEPS}"
  --training.steps "${FORMAL_V3_OPTIMIZER_STEPS}"
  --training.observation_steps "${FORMAL_V3_OBSERVATION_STEPS:-0}"
  --training.num_workers "${NUM_WORKERS:-2}"
  --training.prefetch_factor "${PREFETCH_FACTOR:-256}"
  --training.seed "${SEED}"
  "${OPTIMIZER_ARGS[@]}"
  "${LR_SCHED_ARGS[@]}"
  --checkpoint.folder "${FORMAL_V3_CHECKPOINT_LEAF}"
  --checkpoint.interval "${FORMAL_V3_CHECKPOINT_INTERVAL}"
  --checkpoint.load_step "${CHECKPOINT_LOAD_STEP}"
  "${RESUME_CHECKPOINT_ARGS[@]}"
  --metrics.log_freq "${METRICS_LOG_FREQ}"
  "${VALIDATION_ARGS[@]}"
  --training.data_parallel_replicate_degree 1
  --training.data_parallel_shard_degree -1
)

if [[ "${DRY_RUN}" == "1" ]]; then
  printf 'FORMAL_V3_EXPERIMENT_IDENTITY=%s\n' "${FORMAL_V3_EXPERIMENT_IDENTITY}"
  printf 'FORMAL_V3_EXECUTION_MODE=%s\n' "${FORMAL_V3_EXECUTION_MODE}"
  printf 'FORMAL_V3_MODEL_CONFIG=%s\n' "${FORMAL_V3_MODEL_CONFIG}"
  printf 'FORMAL_V3_DATASET_PATH=%s\n' "${FORMAL_V3_DATASET_PATH}"
  printf 'FORMAL_V3_GPU_COUNT=%s\n' "${FORMAL_V3_GPU_COUNT}"
  printf 'FORMAL_V3_PER_GPU_BATCH_SIZE=%s\n' "${FORMAL_V3_PER_GPU_BATCH_SIZE}"
  printf 'FORMAL_V3_GRADIENT_ACCUMULATION_STEPS=%s\n' "${FORMAL_V3_GRADIENT_ACCUMULATION_STEPS}"
  printf 'FORMAL_V3_OPTIMIZER_STEPS=%s\n' "${FORMAL_V3_OPTIMIZER_STEPS}"
  printf 'FORMAL_V3_OBSERVATION_STEPS=%s\n' "${FORMAL_V3_OBSERVATION_STEPS:-0}"
  printf 'FORMAL_V3_CHECKPOINT_INTERVAL=%s\n' "${FORMAL_V3_CHECKPOINT_INTERVAL}"
  printf 'FORMAL_V3_OUTPUT_LEAF=%s\n' "${FORMAL_V3_OUTPUT_LEAF}"
  printf 'FORMAL_V3_LOG_BASENAME=%s\n' "${FORMAL_V3_LOG_BASENAME}"
  printf 'FORMAL_V3_METRICS_BASENAME=%s\n' "${FORMAL_V3_METRICS_BASENAME}"
  printf 'FORMAL_V3_CHECKPOINT_LEAF=%s\n' "${FORMAL_V3_CHECKPOINT_LEAF}"
  printf 'FORMAL_V3_MANIFEST_BASENAME=%s\n' "${FORMAL_V3_MANIFEST_BASENAME}"
  printf 'FORMAL_V3_WANDB_DIR_LEAF=%s\n' "${FORMAL_V3_WANDB_DIR_LEAF}"
  printf 'FORMAL_V3_WANDB_MODE=%s\n' "${FORMAL_V3_WANDB_MODE}"
  printf 'FORMAL_V3_WANDB_ENTITY=%s\n' "${FORMAL_V3_WANDB_ENTITY}"
  printf 'FORMAL_V3_WANDB_PROJECT=%s\n' "${FORMAL_V3_WANDB_PROJECT}"
  printf 'FORMAL_V3_WANDB_CONFIGURED_RUN_ID=%s\n' "${FORMAL_V3_WANDB_CONFIGURED_RUN_ID}"
  printf 'FORMAL_V3_WANDB_DISPLAY_NAME=%s\n' "${FORMAL_V3_WANDB_DISPLAY_NAME}"
  printf 'FORMAL_V3_WANDB_GROUP=%s\n' "${FORMAL_V3_WANDB_GROUP}"
  printf 'FORMAL_V3_WANDB_JOB_TYPE=%s\n' "${FORMAL_V3_WANDB_JOB_TYPE}"
  printf 'RUN_YAML=%s\n' "${RUN_YAML}"
  printf 'REMOTE_FLAME_DIR=%s\n' "${REMOTE_FLAME_DIR}"
  printf 'PYTHON_BIN=%s\n' "${PYTHON_BIN}"
  printf 'TRAINING_DATASET=%s\n' "${TRAINING_DATASET}"
  printf 'WORKFLOW_EXPERIMENT_OUTPUT_ROOT=%s\n' "${WORKFLOW_EXPERIMENT_OUTPUT_ROOT}"
  printf 'WORKFLOW_OUTPUT_WEIGHT_ROOT=%s\n' "${WORKFLOW_OUTPUT_WEIGHT_ROOT}"
  printf 'WORKFLOW_LOG_ROOT=%s\n' "${WORKFLOW_LOG_ROOT}"
  printf 'WORKFLOW_METRIC_OUTPUT_ROOT=%s\n' "${WORKFLOW_METRIC_OUTPUT_ROOT}"
  printf 'WANDB_DIR=%s\n' "${WANDB_DIR}"
  printf 'WANDB_RUN_ID=%s\n' "${WANDB_RUN_ID}"
  printf 'WANDB_NAME=%s\n' "${WANDB_NAME}"
  printf 'FORMAL_V3_RUN_MANIFEST_PATH=%s\n' "${FORMAL_V3_RUN_MANIFEST_PATH}"
  printf 'WANDB_MODE=%s\n' "${WANDB_MODE}"
  printf 'WANDB_ENTITY=%s\n' "${WANDB_ENTITY}"
  printf 'WANDB_PROJECT=%s\n' "${WANDB_PROJECT}"
  printf 'WANDB_GROUP=%s\n' "${WANDB_GROUP}"
  printf 'WANDB_JOB_TYPE=%s\n' "${WANDB_JOB_TYPE}"
  printf 'FORMAL_V3_WANDB_ONLINE_CHECK=%s\n' "${FORMAL_V3_WANDB_ONLINE_CHECK}"
  printf 'CUDA_VISIBLE_DEVICES=%s\n' "${CUDA_VISIBLE_DEVICES}"
  printf 'NGPU=%s\n' "${NGPU}"
  printf 'BATCH_SIZE=%s\n' "${BATCH_SIZE}"
  printf 'GRAD_ACCUM=%s\n' "${GRAD_ACCUM}"
  printf 'SEQ_LEN=%s\n' "${SEQ_LEN}"
  printf 'CHECKPOINT_INTERVAL=%s\n' "${CHECKPOINT_INTERVAL}"
  printf 'MODEL_CONFIG_PATH=%s\n' "${MODEL_CONFIG_PATH}"
  printf 'TRAIN_CMD='
  printf '%q ' "${TRAIN_CMD[@]}"
  printf '\n'
  exit 0
fi

cd "${REMOTE_FLAME_DIR}"
exec "${TRAIN_CMD[@]}"
