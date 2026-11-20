#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOCAL_FLAME_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PATHS_YAML="${PATHS_YAML:-configs/anonymous_moe_open_source_clean_paths.example.yaml}"
RUN_YAML=""
DRY_RUN=0
VALIDATION_ONLY="${VALIDATION_ONLY:-0}"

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

for config in PATHS_YAML RUN_YAML; do
  config_path="${!config}"
  if [[ "${config_path}" != /* ]]; then
    if [[ -f "${config_path}" ]]; then
      printf -v "${config}" '%s/%s' "${PWD}" "${config_path}"
    else
      printf -v "${config}" '%s/%s' "${LOCAL_FLAME_DIR}" "${config_path}"
    fi
  fi
done

PATH_EXPORTS="$("${PYTHON_FOR_PATHS:-python3}" "${SCRIPT_DIR}/path_yaml_exports.py" shell "${PATHS_YAML}")"
RUN_EXPORTS="$("${PYTHON_FOR_PATHS:-python3}" "${SCRIPT_DIR}/formal_v3_run_yaml.py" shell "${RUN_YAML}")"
eval "${PATH_EXPORTS}"
eval "${RUN_EXPORTS}"
SOURCE_TRAINING_RUN_IDENTITY="${FORMAL_V3_EXPERIMENT_IDENTITY}"

# Resolve configured paths against the project before changing into flame.
if [[ "${WORKFLOW_REMOTE_PROJECT_ROOT}" != /* ]]; then
  WORKFLOW_REMOTE_PROJECT_ROOT="${LOCAL_FLAME_DIR}/../${WORKFLOW_REMOTE_PROJECT_ROOT}"
fi
WORKFLOW_REMOTE_PROJECT_ROOT="$(cd -- "${WORKFLOW_REMOTE_PROJECT_ROOT}" && pwd)"
REMOTE_FLAME_DIR="${WORKFLOW_REMOTE_PROJECT_ROOT}/flame"
PATH_KEYS=(
  WORKFLOW_PYTHON_ENV_PATH WORKFLOW_DATASET_ROOT WORKFLOW_TOKENIZER_PATH
  WORKFLOW_EXPERIMENT_OUTPUT_ROOT WORKFLOW_LOG_ROOT WORKFLOW_METRIC_OUTPUT_ROOT
  HF_HOME HF_DATASETS_CACHE HUGGINGFACE_HUB_CACHE TRANSFORMERS_CACHE TORCH_HOME
  WANDB_DIR TRITON_CACHE_DIR QUACK_CACHE_DIR XDG_CACHE_HOME TMPDIR TRITON_PTXAS_PATH
  CANONICAL_DATA_FILES CANONICAL_DATA_FILES_PATH VALIDATION_DATA_FILES VALIDATION_DATA_FILES_PATH
)
if [[ "${PATH_EXPORTS}" == *$'\nexport PYTHONPATH='* ]]; then
  PATH_KEYS+=(PYTHONPATH)
fi
for path_key in "${PATH_KEYS[@]}"; do
  path_value="${!path_key:-}"
  if [[ -n "${path_value}" && "${path_value}" != /* ]]; then
    printf -v "${path_key}" '%s/%s' "${WORKFLOW_REMOTE_PROJECT_ROOT}" "${path_value#./}"
  fi
done

if [[ "${FORMAL_V3_DATASET_PATH}" = /* ]]; then
  if [[ "${FORMAL_V3_DATASET_PATH}" != "${WORKFLOW_DATASET_ROOT}" ]]; then
    echo "Absolute Formal V3 dataset_path must equal WORKFLOW_DATASET_ROOT, got ${FORMAL_V3_DATASET_PATH}" >&2
    exit 2
  fi
else
  FORMAL_V3_DATASET_PATH="${WORKFLOW_DATASET_ROOT%/}"
  export FORMAL_V3_DATASET_PATH
fi
MODEL_CONFIG_PATH="${REMOTE_FLAME_DIR}/${FORMAL_V3_MODEL_CONFIG}"
if [[ ! -f "${MODEL_CONFIG_PATH}" ]]; then
  echo "Formal V3 model config does not exist: ${FORMAL_V3_MODEL_CONFIG}" >&2
  exit 2
fi

case "${FORMAL_V3_EXECUTION_MODE}" in
  smoke)
    if [[ "${FORMAL_V3_WANDB_MODE}" != "offline" || "${FORMAL_V3_WANDB_JOB_TYPE}" != "smoke" ]]; then
      echo "D004 smoke YAML must request offline W&B with job type smoke" >&2
      exit 2
    fi
    ;;
  formal)
    if [[ "${FORMAL_V3_WANDB_MODE}" != "online" ]] ||
      [[ "${FORMAL_V3_WANDB_JOB_TYPE}" != "formal" && "${FORMAL_V3_WANDB_JOB_TYPE}" != "formal-"* ]]; then
      echo "Formal V3 formal YAML must request online W&B with job type formal or formal-*" >&2
      exit 2
    fi
    ;;
  aux-comparison)
    if [[ "${VALIDATION_ONLY}" != "1" || "${FORMAL_V3_WANDB_MODE}" != "offline" || "${FORMAL_V3_WANDB_JOB_TYPE}" != "aux-comparison" ]]; then
      echo "AUX comparison YAML must be validation-only with offline W&B and job type aux-comparison" >&2
      exit 2
    fi
    ;;
  *)
    echo "execution_mode must be smoke, formal, or aux-comparison, got ${FORMAL_V3_EXECUTION_MODE}" >&2
    exit 2
    ;;
esac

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

VALIDATION_CHECKPOINT_ARGS=()
if [[ "${VALIDATION_ONLY}" == "1" ]]; then
  : "${VALIDATION_CHECKPOINT_PATH:?VALIDATION_CHECKPOINT_PATH must name the exact read-only step-* directory}"
  : "${VALIDATION_IDENTITY:?VALIDATION_IDENTITY must supply the fresh evaluation identity}"
  : "${VALIDATION_EVALUATOR_SEMANTIC_HASH:?VALIDATION_EVALUATOR_SEMANTIC_HASH must be a verified SHA256}"
  : "${VALIDATION_TOKENIZER_DIGEST:?VALIDATION_TOKENIZER_DIGEST must be the verified actual-config digest}"
  : "${VALIDATION_GPU_UUID_ALLOCATION:?VALIDATION_GPU_UUID_ALLOCATION must be the verified scheduler GPU UUID list}"
  if [[ "${VALIDATION_CHECKPOINT_PATH}" != /* || ! -s "${VALIDATION_CHECKPOINT_PATH}/.metadata" ]]; then
    echo "VALIDATION_CHECKPOINT_PATH must be an absolute complete DCP step directory, got ${VALIDATION_CHECKPOINT_PATH}" >&2
    exit 2
  fi
  if ! "${PYTHON_FOR_PATHS:-python3}" -c 'import pathlib,sys; sys.path.insert(0, sys.argv[2]); from scripts.formal_v3_run_yaml import validate_checkpoint_complete; sys.exit(0 if validate_checkpoint_complete(pathlib.Path(sys.argv[1])) else 1)' "${VALIDATION_CHECKPOINT_PATH}" "${LOCAL_FLAME_DIR}"; then
    echo "VALIDATION_CHECKPOINT_PATH must pass the complete DCP checkpoint validator: ${VALIDATION_CHECKPOINT_PATH}" >&2
    exit 2
  fi
  if [[ ( "${VALIDATION_IDENTITY}" != formal-v3-validation-* && "${VALIDATION_IDENTITY}" != aux-comparison-validation-* ) || "${VALIDATION_IDENTITY}" == */* ]]; then
    echo "VALIDATION_IDENTITY must be one slash-free formal-v3-validation-* or aux-comparison-validation-* identity" >&2
    exit 2
  fi
  VALIDATION_CHECKPOINT_BASENAME="${VALIDATION_CHECKPOINT_PATH##*/}"
  VALIDATION_CHECKPOINT_STEP="${VALIDATION_CHECKPOINT_BASENAME#step-}"
  if [[ "${VALIDATION_CHECKPOINT_BASENAME}" != "step-${VALIDATION_CHECKPOINT_STEP}" || ! "${VALIDATION_CHECKPOINT_STEP}" =~ ^[0-9]+$ ]]; then
    echo "VALIDATION_CHECKPOINT_PATH basename must be numeric step-*, got ${VALIDATION_CHECKPOINT_BASENAME}" >&2
    exit 2
  fi
  for digest in "${VALIDATION_EVALUATOR_SEMANTIC_HASH}" "${VALIDATION_TOKENIZER_DIGEST}"; do
    if [[ ! "${digest}" =~ ^[0-9a-f]{64}$ ]]; then
      echo "validation evaluator/tokenizer digests must be lowercase SHA256 values" >&2
      exit 2
    fi
  done
  if [[ "${VALIDATION_DATA_FILES}" != /* || ! -s "${VALIDATION_DATA_FILES}" ]]; then
    echo "VALIDATION_DATA_FILES must name one nonempty absolute D004 manifest for validation-only mode" >&2
    exit 2
  fi
  EXPECTED_VALIDATION_DATA_FILES="${WORKFLOW_DATASET_ROOT%/}/validation_files.txt"
  if [[ "${VALIDATION_DATA_FILES}" != "${EXPECTED_VALIDATION_DATA_FILES}" ]]; then
    echo "VALIDATION_DATA_FILES must equal ${EXPECTED_VALIDATION_DATA_FILES}" >&2
    exit 2
  fi
  VALIDATION_D003_MANIFEST_SHA256="$(sha256sum "${VALIDATION_DATA_FILES}" | awk '{print $1}')"
  VALIDATION_PRECISION="$("${PYTHON_FOR_PATHS:-python3}" -c 'import json,sys; print(json.load(open(sys.argv[1], encoding="utf-8"))["torch_dtype"])' "${MODEL_CONFIG_PATH}")"
  if [[ "${VALIDATION_PRECISION}" != "bfloat16" ]]; then
    echo "validation-only Formal V3 precision must be bfloat16, got ${VALIDATION_PRECISION}" >&2
    exit 2
  fi
  IFS=',' read -r -a VALIDATION_GPU_UUIDS <<< "${VALIDATION_GPU_UUID_ALLOCATION}"
  if [[ "${#VALIDATION_GPU_UUIDS[@]}" -ne "${FORMAL_V3_GPU_COUNT}" || "${VALIDATION_GPU_UUID_ALLOCATION}" != "${CUDA_VISIBLE_DEVICES}" ]]; then
    echo "VALIDATION_GPU_UUID_ALLOCATION must equal the scheduler allocation and GPU count" >&2
    exit 2
  fi
  for validation_gpu_uuid in "${VALIDATION_GPU_UUIDS[@]}"; do
    if [[ ! "${validation_gpu_uuid}" =~ ^GPU- ]]; then
      echo "VALIDATION_GPU_UUID_ALLOCATION entries must be GPU UUIDs" >&2
      exit 2
    fi
  done
  VALIDATION_IDENTITY_TIMESTAMP="${VALIDATION_IDENTITY##*-}"
  if [[ ! "${VALIDATION_IDENTITY_TIMESTAMP}" =~ ^[0-9]{8}T[0-9]{6}Z$ ]]; then
    echo "VALIDATION_IDENTITY must end in a UTC YYYYMMDDTHHMMSSZ timestamp" >&2
    exit 2
  fi
  VALIDATION_TIMESTAMP_UTC="$("${PYTHON_FOR_PATHS:-python3}" -c 'from datetime import datetime; import sys; print(datetime.strptime(sys.argv[1], "%Y%m%dT%H%M%SZ").strftime("%Y-%m-%dT%H:%M:%SZ"))' "${VALIDATION_IDENTITY_TIMESTAMP}")"
  EFFECTIVE_VALIDATION_TARGET_TOKENS="${VALIDATION_TOKENS:-100000000}"
  EFFECTIVE_VALIDATION_BATCH_SIZE="${VALIDATION_BATCH_SIZE:-${FORMAL_V3_PER_GPU_BATCH_SIZE}}"
  EFFECTIVE_VALIDATION_SEQUENCE_LENGTH="${VALIDATION_SEQ_LEN:-${SEQ_LEN}}"
  if [[ "${EFFECTIVE_VALIDATION_SEQUENCE_LENGTH}" != "4096" ]]; then
    echo "validation-only sequence length must be 4096, got ${EFFECTIVE_VALIDATION_SEQUENCE_LENGTH}" >&2
    exit 2
  fi
  FORMAL_V3_EXPERIMENT_IDENTITY="${VALIDATION_IDENTITY}"
  FORMAL_V3_OUTPUT_LEAF="${VALIDATION_IDENTITY}"
  FORMAL_V3_LOG_BASENAME="${VALIDATION_IDENTITY}-logs"
  FORMAL_V3_METRICS_BASENAME="${VALIDATION_IDENTITY}-metrics"
  FORMAL_V3_CHECKPOINT_LEAF="checkpoint"
  FORMAL_V3_MANIFEST_BASENAME="${VALIDATION_IDENTITY}-manifest"
  FORMAL_V3_WANDB_DIR_LEAF="${VALIDATION_IDENTITY}-wandb"
  FORMAL_V3_WANDB_MODE=offline
  FORMAL_V3_WANDB_CONFIGURED_RUN_ID="${VALIDATION_IDENTITY}"
  FORMAL_V3_WANDB_DISPLAY_NAME="${VALIDATION_IDENTITY}"
  FORMAL_V3_WANDB_JOB_TYPE="${FORMAL_V3_EXECUTION_MODE}-validation-only"
  export FORMAL_V3_SOURCE_TRAINING_RUN_IDENTITY="${SOURCE_TRAINING_RUN_IDENTITY}"
  export FORMAL_V3_SOURCE_CHECKPOINT_PATH="${VALIDATION_CHECKPOINT_PATH}"
  export FORMAL_V3_SOURCE_CHECKPOINT_STEP="${VALIDATION_CHECKPOINT_STEP}"
  export FORMAL_V3_VALIDATION_EVALUATOR_SEMANTIC_HASH="${VALIDATION_EVALUATOR_SEMANTIC_HASH}"
  export FORMAL_V3_VALIDATION_TOKENIZER_DIGEST="${VALIDATION_TOKENIZER_DIGEST}"
  export FORMAL_V3_VALIDATION_D003_MANIFEST_SHA256="${VALIDATION_D003_MANIFEST_SHA256}"
  export FORMAL_V3_VALIDATION_PRECISION="${VALIDATION_PRECISION}"
  export FORMAL_V3_VALIDATION_SEQUENCE_LENGTH="${EFFECTIVE_VALIDATION_SEQUENCE_LENGTH}"
  export FORMAL_V3_VALIDATION_GPU_UUID_ALLOCATION="${VALIDATION_GPU_UUID_ALLOCATION}"
  export FORMAL_V3_VALIDATION_TIMESTAMP_UTC="${VALIDATION_TIMESTAMP_UTC}"
  export FORMAL_V3_VALIDATION_TARGET_TOKENS="${EFFECTIVE_VALIDATION_TARGET_TOKENS}"
  export FORMAL_V3_VALIDATION_BATCH_SIZE="${EFFECTIVE_VALIDATION_BATCH_SIZE}"
  export FORMAL_V3_VALIDATION_GPU_COUNT="${FORMAL_V3_GPU_COUNT}"
  export FORMAL_V3_VALIDATION_DATA_FILES_PATH="${VALIDATION_DATA_FILES}"
  VALIDATION_CHECKPOINT_ARGS=(
    --checkpoint.initial_load_path "${VALIDATION_CHECKPOINT_PATH}"
    --checkpoint.no_initial_load_model_weights_only
    --checkpoint.exclude_from_loading optimizer,lr_scheduler,dataloader
  )
elif [[ "${VALIDATION_ONLY}" != "0" ]]; then
  echo "VALIDATION_ONLY must be 0 or 1, got ${VALIDATION_ONLY}" >&2
  exit 2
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

if [[ "${VALIDATION_ONLY}" == "1" ]]; then
  for fresh_path in \
    "${WORKFLOW_EXPERIMENT_OUTPUT_ROOT}" \
    "${WORKFLOW_LOG_ROOT}" \
    "${WORKFLOW_METRIC_OUTPUT_ROOT}" \
    "${WANDB_DIR}"; do
    if [[ -e "${fresh_path}" ]]; then
      echo "validation-only output identity is not fresh: ${fresh_path}" >&2
      exit 2
    fi
  done
fi

if [[ "${VALIDATION_ONLY}" == "1" ]]; then
  FORMAL_V3_RUN_MANIFEST_PATH="${WORKFLOW_METRIC_OUTPUT_ROOT}/${FORMAL_V3_MANIFEST_BASENAME}.json"
else
  FORMAL_V3_RUN_MANIFEST_PATH="$("${PYTHON_FOR_PATHS:-python3}" "${SCRIPT_DIR}/formal_v3_run_yaml.py" manifest "${RUN_YAML}" --metric-output-root "${METRIC_OUTPUT_BASE}")"
fi
export FORMAL_V3_RUN_MANIFEST_PATH

PYTHON_BIN="${WORKFLOW_PYTHON_ENV_PATH}/bin/python"
JOB_CONFIG_REL="${JOB_CONFIG_REL:-flame/models/fla.toml}"
TRAINING_DATASET="${FORMAL_V3_DATASET_PATH}"
TRAINING_DATASET_NAME=""

export PATH="${WORKFLOW_PYTHON_ENV_PATH}/bin:${PATH}"
export PYTHONPATH="${REMOTE_FLAME_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONSAFEPATH=0
export PYTHONDONTWRITEBYTECODE=1
export WANDB_MODE="${FORMAL_V3_WANDB_MODE}"
export WANDB_ENTITY="${FORMAL_V3_WANDB_ENTITY}"
export WANDB_PROJECT="${FORMAL_V3_WANDB_PROJECT}"
if [[ "${VALIDATION_ONLY}" == "1" ]]; then
  WANDB_RUN_ID="${FORMAL_V3_WANDB_CONFIGURED_RUN_ID}"
elif [[ "${FORMAL_V3_EXECUTION_MODE}" == "formal" ]]; then
  WANDB_RUN_ID="${WANDB_RUN_ID:-${FORMAL_V3_WANDB_CONFIGURED_RUN_ID}}"
else
  WANDB_RUN_ID="${FORMAL_V3_WANDB_CONFIGURED_RUN_ID}"
fi
export WANDB_RUN_ID
export WANDB_NAME="${FORMAL_V3_WANDB_DISPLAY_NAME}"
export WANDB_GROUP="${FORMAL_V3_WANDB_GROUP}"
export WANDB_JOB_TYPE="${FORMAL_V3_WANDB_JOB_TYPE}"
# Disable the extra Formal-only fail-closed W&B contract.
export FORMAL_V3_WANDB_CONTRACT=0
export ROUTER_HEALTH=1
export ROUTER_HEALTH_DISAGREEMENT=1
export PES_ON_VALIDATION_ANCHOR=1
export METRICS_LOG_FREQ=5
if [[ "${FORMAL_V3_EXECUTION_MODE}" == "formal" ]]; then
  export METRICS_LOG_FREQ=10
fi

if [[ "${VALIDATION_ONLY}" == "1" ]]; then
  export WANDB_MODE=offline
  export FORMAL_V3_VALIDATION_ONLY=1
  export FORMAL_V3_WANDB_ONLINE_CHECK=not_applicable_validation_only
elif [[ "${DRY_RUN}" == "1" ]]; then
  export WANDB_MODE=offline
  export FORMAL_V3_WANDB_ONLINE_CHECK="not_run_dry_run"
elif [[ "${FORMAL_V3_EXECUTION_MODE}" == "formal" ]]; then
  if timeout "${WANDB_VERIFY_TIMEOUT:-10}" "${PYTHON_BIN}" -m wandb login --verify >/dev/null 2>&1; then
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
VALIDATION_ONLY_ARGS=()
if [[ "${VALIDATION_ONLY}" == "1" ]]; then
  VALIDATION_ONLY_ARGS=(--validation.only)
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
    "${VALIDATION_ONLY_ARGS[@]}"
    --validation.dataset "${VALIDATION_DATASET:-${TRAINING_DATASET}}"
    --validation.dataset_name "${VALIDATION_DATASET_NAME:-${TRAINING_DATASET_NAME}}"
    --validation.dataset_split "${VALIDATION_DATASET_SPLIT:-${WORKFLOW_DATASET_SPLIT}}"
    --validation.data_files "${VALIDATION_DATA_FILES}"
    --validation.tokens "${EFFECTIVE_VALIDATION_TARGET_TOKENS:-${VALIDATION_TOKENS:-100000000}}"
    --validation.batch_size "${EFFECTIVE_VALIDATION_BATCH_SIZE:-${VALIDATION_BATCH_SIZE:-${FORMAL_V3_PER_GPU_BATCH_SIZE}}}"
    --validation.seq_len "${EFFECTIVE_VALIDATION_SEQUENCE_LENGTH:-${VALIDATION_SEQ_LEN:-${SEQ_LEN}}}"
    --validation.num_workers "${VALIDATION_NUM_WORKERS:-0}"
    --validation.pes_token_sample_size "${VALIDATION_PES_TOKEN_SAMPLE_SIZE:-1024}"
    --validation.enable_pes
    --validation.enable_routing_variance
    --validation.enable_load_balance
  )
fi

MODEL_VARIANT="$("${PYTHON_FOR_PATHS:-python3}" - "${MODEL_CONFIG_PATH}" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as handle:
    model = json.load(handle)
print(f"{model.get('experiment_family', '')}/{model.get('formal_v1_method', '')}")
PY
)"
case "${MODEL_VARIANT}" in
  formal-v3/direct)
    TRAIN_MODULE="flame.train_anonymous_moe_direct_debug_centered_query_radius_select_formal_runtime"
    export WANDB_RUN_GROUP="${FORMAL_V3_WANDB_GROUP}"
    ;;
  formal-v3-aux-loss-paper-aligned/*)
    TRAIN_MODULE="flame.train_formal_v3_aux_loss_paper_aligned"
    ;;
  *)
    TRAIN_MODULE="flame.train_formal_v3"
    ;;
esac

TRAIN_MODULE="${FORMAL_V3_TRAINER_MODULE:-${TRAIN_MODULE}}"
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
  --training.num_workers "${NUM_WORKERS:-2}"
  --training.prefetch_factor "${PREFETCH_FACTOR:-256}"
  --training.seed "${FORMAL_V3_SEED}"
  "${OPTIMIZER_ARGS[@]}"
  "${LR_SCHED_ARGS[@]}"
  --checkpoint.folder "${FORMAL_V3_CHECKPOINT_LEAF}"
  --checkpoint.interval "${FORMAL_V3_CHECKPOINT_INTERVAL}"
  --checkpoint.load_step "${CHECKPOINT_LOAD_STEP}"
  "${VALIDATION_CHECKPOINT_ARGS[@]}"
  --metrics.log_freq "${METRICS_LOG_FREQ}"
  --metrics.enable_load_balance
  --metrics.enable_pes
  --metrics.pes_token_sample_size "${PES_TOKEN_SAMPLE_SIZE:-64}"
  --metrics.pes_on_validation_anchor
  --metrics.enable_routing_variance
  --metrics.router_health
  --metrics.router_health_disagreement
  --metrics.router_health_anchor_tokens "${ROUTER_HEALTH_ANCHOR_TOKENS:-256}"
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
  printf 'FORMAL_V3_VALIDATION_ONLY=%s\n' "${FORMAL_V3_VALIDATION_ONLY:-0}"
  printf 'VALIDATION_CHECKPOINT_PATH=%s\n' "${VALIDATION_CHECKPOINT_PATH:-}"
  printf 'VALIDATION_IDENTITY=%s\n' "${VALIDATION_IDENTITY:-}"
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

cd -- "${REMOTE_FLAME_DIR}"
exec "${TRAIN_CMD[@]}"
