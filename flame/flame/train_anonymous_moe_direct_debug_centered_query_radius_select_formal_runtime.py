# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import hashlib
import json
import itertools
import math
import os
import random
import re
import signal
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np


def _configure_triton_cache_per_rank() -> None:
    """Pin Triton autotune cache per local rank (opt-in via TRITON_CACHE_PER_RANK).

    Shared NFS TRITON_CACHE_DIR + concurrent multi-GPU autotune races and yields
    FileNotFoundError on *.json metadata during the first forward.
    """
    if os.environ.get("TRITON_CACHE_PER_RANK", "").strip().lower() not in (
        "1",
        "true",
        "yes",
    ):
        return
    local_rank = os.environ.get("LOCAL_RANK")
    if local_rank is None:
        return
    job = os.environ.get("SLURM_JOB_ID", "local")
    node = os.environ.get("SLURM_NODEID", os.environ.get("NODE_RANK", "0"))
    base = os.environ.get("TRITON_CACHE_BASE", f"/tmp/triton_{job}")
    cache = f"{base}/n{node}/r{local_rank}"
    os.makedirs(cache, exist_ok=True)
    os.environ["TRITON_CACHE_DIR"] = cache


_configure_triton_cache_per_rank()

import fla  # noqa
import torch
from fla.modules.fused_linear_cross_entropy import FusedLinearCrossEntropyLoss
from fla.ops.utils import prepare_position_ids
from torch.distributed.elastic.multiprocessing.errors import record
from torchtitan.components.checkpoint import CheckpointManager
from torchtitan.components.ft import FTParallelDims, init_ft_manager
from torchtitan.components.loss import build_cross_entropy_loss
from torchtitan.components.lr_scheduler import build_lr_schedulers
import torchtitan.components.metrics as titan_metrics
from torchtitan.components.metrics import build_device_memory_monitor, build_metrics_processor, ensure_pp_loss_visible
# from torchtitan.components.optimizer import build_optimizers
from torchtitan.distributed import ParallelDims
from torchtitan.distributed import utils as dist_utils
from torchtitan.protocols.model_converter import build_model_converters
from torchtitan.protocols.train_spec import TrainSpec, get_train_spec, register_train_spec
from torchtitan.tools import utils
from torchtitan.tools.logging import init_logger, logger
from torchtitan.tools.profiling import maybe_enable_memory_snapshot, maybe_enable_profiling

from custom_components.optimizer import (
    build_optimizers,
    DecoupledOptimizersContainer,
    GRAD_LM_ATTR,
    GRAD_AUX_ATTR,
)

from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoTokenizer

import custom_models
from custom_models.moe_transformer.configuration_moe_transformer_formal_v3 import MoETransformerConfig as FormalV3MoETransformerConfig
from custom_models.moe_transformer.modeling_moe_transformer_anonymous_moe_direct_debug_centered_query_radius_select_formal_runtime import (
    MoETransformerForCausalLM as FormalV3MoETransformerForCausalLM,
    MoETransformerModel as FormalV3MoETransformerModel,
)
from custom_components.moe_load_balance_formal_v1 import aggregate_expert_token_metrics
from custom_components.moe_load_balance_formal_v1 import update_loss_free_biases_after_optimizer_step
from flame.components.checkpoint import TrainState
from flame.config_manager import JobConfig
from flame.data import (
    build_canonical_global_dataloader,
    build_dataloader,
    build_dataset,
    resolve_canonical_parquet_files,
    validate_canonical_train_validation_files,
)
from flame.models.parallelize_fla import parallelize_fla
from flame.models.pipeline_fla import pipeline_fla
from flame.resume_lr import (
    resolve_wsd_decay_steps_and_checkpoint_milestones,
    validate_checkpoint_resume_lr_state,
)
from flame.tools.utils import get_nparams_and_flops
from flame.wandb_resume import apply_i002_wandb_resume_settings, retain_paper_training_metrics
from scripts.formal_v3_run_yaml import (
    FORMAL_V3_CHECKPOINT_SCHEMA_IDENTITY,
    manage_formal_checkpoint_lifecycle,
)

AutoConfig.register(FormalV3MoETransformerConfig.model_type, FormalV3MoETransformerConfig, exist_ok=True)
AutoModel.register(FormalV3MoETransformerConfig, FormalV3MoETransformerModel, exist_ok=True)
AutoModelForCausalLM.register(FormalV3MoETransformerConfig, FormalV3MoETransformerForCausalLM, exist_ok=True)


_FORMAL_V1_LAST_VALUE_LAYER_PREFIXES = (
    "maxvio_optimizer_batch_merged/layer_",
    "maxvio_train_history_cumulative/layer_",
)

_ROUTING_VARIANCE_STATE_FIELDS = (
    "rv_sum_scores",
    "rv_sum_sq_scores",
    "rv_total_token_count",
)


def _run_formal_checkpoint_lifecycle(
    *,
    checkpoint_root: Path,
    saved_step: int,
    milestone_steps: set[int],
    device: torch.device,
) -> None:
    """Run filesystem lifecycle work on global rank zero and propagate failure."""
    owner_error: Exception | None = None
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    if torch.distributed.is_initialized():
        torch.distributed.barrier()
    if rank == 0:
        try:
            manage_formal_checkpoint_lifecycle(
                checkpoint_root=checkpoint_root,
                saved_step=saved_step,
                milestone_steps=milestone_steps,
                schema_identity=FORMAL_V3_CHECKPOINT_SCHEMA_IDENTITY,
                emit=lambda message: logger.info("%s", message),
            )
        except Exception as exc:
            owner_error = exc
            logger.exception(
                "[checkpoint-lifecycle] global rank zero lifecycle owner failed"
            )

    failed = torch.tensor(
        [1 if owner_error is not None else 0], dtype=torch.int32, device=device
    )
    if torch.distributed.is_initialized():
        torch.distributed.all_reduce(failed, op=torch.distributed.ReduceOp.MAX)
    if int(failed.item()) != 0:
        logger.warning(
            "[checkpoint-lifecycle] lifecycle check failed; training continues"
        )


def _routing_variance_local_tensor(value: torch.Tensor) -> torch.Tensor:
    """Return the local storage that backs a Tensor or DTensor buffer."""
    if hasattr(value, "to_local"):
        return value.to_local()
    return value


@torch.no_grad()
def _snapshot_routing_variance_state(model_parts) -> list[tuple[object, ...]]:
    """Capture replicated routing-variance state before one metric forward."""
    snapshots: list[tuple[object, ...]] = []
    for model_part in model_parts:
        for module in model_part.modules():
            if not all(hasattr(module, field) for field in _ROUTING_VARIANCE_STATE_FIELDS):
                continue
            snapshots.append(
                (
                    module,
                    *(
                        _routing_variance_local_tensor(getattr(module, field))
                        .detach()
                        .clone()
                        for field in _ROUTING_VARIANCE_STATE_FIELDS
                    ),
                )
            )
    return snapshots


@torch.no_grad()
def _globalize_routing_variance_state(
    model_parts,
    snapshots: list[tuple[object, ...]],
    process_group,
) -> None:
    """Reduce new metric moments before accumulating replicated state."""
    metric_dicts = [
        module.custom_metrics
        for model_part in model_parts
        for module in model_part.modules()
        if isinstance(getattr(module, "custom_metrics", None), dict)
    ]
    for module, before_sum, before_sum_sq, before_count in snapshots:
        current_sum = _routing_variance_local_tensor(module.rv_sum_scores)
        current_sum_sq = _routing_variance_local_tensor(module.rv_sum_sq_scores)
        current_count = _routing_variance_local_tensor(module.rv_total_token_count)
        batch_sum = current_sum - before_sum
        batch_sum_sq = current_sum_sq - before_sum_sq
        batch_count = current_count - before_count
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(
                batch_sum, op=torch.distributed.ReduceOp.SUM, group=process_group
            )
            torch.distributed.all_reduce(
                batch_sum_sq, op=torch.distributed.ReduceOp.SUM, group=process_group
            )
            torch.distributed.all_reduce(
                batch_count, op=torch.distributed.ReduceOp.SUM, group=process_group
            )
        current_sum.copy_(before_sum + batch_sum)
        current_sum_sq.copy_(before_sum_sq + batch_sum_sq)
        current_count.copy_(before_count + batch_count)

        batch_n = int(batch_count.item())
        total_n = int(current_count.item())
        if batch_n > 0:
            batch_mean = batch_sum / batch_n
            batch_mean_sq = batch_sum_sq / batch_n
            batch_variance = (batch_mean_sq - batch_mean * batch_mean).clamp_min(0.0)
            module.latest_routing_var_batch = float(batch_variance.mean().item())
            module.latest_rv_token_count = batch_n
        if total_n > 0:
            global_mean = current_sum / total_n
            global_mean_sq = current_sum_sq / total_n
            global_variance = (global_mean_sq - global_mean * global_mean).clamp_min(0.0)
            module.latest_routing_var_global = float(global_variance.mean().item())

        layer_idx = int(module.layer_idx)
        for metrics in metric_dicts:
            metrics[f"routing_var_batch/layer_{layer_idx:02d}"] = float(
                module.latest_routing_var_batch
            )
            metrics[f"routing_var_global/layer_{layer_idx:02d}"] = float(
                module.latest_routing_var_global
            )


def _formal_v3_shifted_target_count(labels: torch.Tensor, ignore_index: int = -100) -> int:
    """Count causal targets after the model's one-token left shift."""
    if labels.ndim < 2 or labels.shape[-1] <= 1:
        return 0
    return int((labels[..., 1:] != ignore_index).sum().item())


def _formal_v3_maxvio_from_counts(counts: torch.Tensor) -> float:
    """Compute paper MaxVio from one complete additive expert-count vector."""
    counts = torch.as_tensor(counts, dtype=torch.float64)
    mean = counts.mean()
    if counts.numel() == 0 or float(mean.item()) <= 0.0:
        return 0.0
    return float(((counts.max() - mean) / mean).item())


def _formal_v3_finalize_validation_metrics(
    *,
    loss_sum: float,
    target_count: int,
    layer_expert_counts: tuple[torch.Tensor, ...] | list[torch.Tensor],
    layer_routed_tokens: tuple[int, ...] | list[int],
    layer_top_k: tuple[int, ...] | list[int],
) -> dict[str, object]:
    """Finalize already globally pooled frozen-validation additive statistics."""
    if not (len(layer_expert_counts) == len(layer_routed_tokens) == len(layer_top_k)):
        raise ValueError("validation layer metric lengths must match")
    if target_count <= 0:
        raise ValueError("validation shifted-target count must be positive")
    counts = [torch.as_tensor(value).round().to(torch.int64).cpu() for value in layer_expert_counts]
    maxvio = [_formal_v3_maxvio_from_counts(value) for value in counts]
    lm_loss = float(loss_sum) / max(1, int(target_count))
    conservation = [
        int(value.sum().item()) == int(tokens) * int(top_k)
        for value, tokens, top_k in zip(counts, layer_routed_tokens, layer_top_k)
    ]
    if not all(conservation):
        raise RuntimeError("validation routed-expert assignment counts do not conserve")
    return {
        "loss_numerator": float(loss_sum),
        "shifted_target_count": int(target_count),
        "lm_loss": lm_loss,
        "perplexity": math.exp(lm_loss),
        "expert_counts_per_layer": [value.tolist() for value in counts],
        "valid_routed_tokens_per_layer": [int(value) for value in layer_routed_tokens],
        "count_conservation_per_layer": conservation,
        "maxvio_per_layer": maxvio,
        "maxvio": sum(maxvio) / len(maxvio) if maxvio else 0.0,
    }


def _formal_v3_validation_state_hash(model_parts) -> str:
    """Hash tensors and future-affecting Python/config/mode state."""
    digest = hashlib.sha256()

    def update_value(label: str, value) -> None:
        digest.update(label.encode())
        if isinstance(value, torch.Tensor):
            tensor = value.detach()
            if hasattr(tensor, "full_tensor"):
                tensor = tensor.full_tensor()
            tensor = tensor.cpu().contiguous()
            digest.update(f"tensor:{tensor.dtype}:{tuple(tensor.shape)}".encode())
            digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(value, dict):
            for key in sorted(value, key=str):
                update_value(f"{label}[{key!r}]", value[key])
        elif isinstance(value, (list, tuple)):
            digest.update(f"{type(value).__name__}:{len(value)}".encode())
            for index, item in enumerate(value):
                update_value(f"{label}[{index}]", item)
        elif value is None or isinstance(value, (bool, int, float, str)):
            digest.update(repr(value).encode())
        else:
            digest.update(f"{type(value).__module__}.{type(value).__qualname__}".encode())

    for part_index, model_part in enumerate(model_parts):
        for name, value in sorted(model_part.named_parameters()):
            update_value(f"part:{part_index}:parameter:{name}", value)
        for name, value in sorted(model_part.named_buffers()):
            update_value(f"part:{part_index}:buffer:{name}", value)
        config = getattr(model_part, "config", None)
        if config is not None and hasattr(config, "to_dict"):
            update_value(f"part:{part_index}:config", config.to_dict())
        for module_name, module in sorted(model_part.named_modules()):
            update_value(
                f"part:{part_index}:module:{module_name}:training", module.training
            )
            for name, value in sorted(vars(module).items()):
                if name.startswith(("_step_", "_last_", "_prev_")) or name.endswith(
                    "_forward_id"
                ):
                    update_value(
                        f"part:{part_index}:module:{module_name}:python:{name}", value
                    )
    return digest.hexdigest()


def _replay_first_batch_after_hybrid_v3_bootstrap(data_iterator, bootstrap_forward):
    """Run bootstrap on the first batch, restore RNG state, then replay it."""
    first_batch = next(data_iterator)
    python_rng_state = random.getstate()
    numpy_rng_state = np.random.get_state()
    cpu_rng_state = torch.get_rng_state()
    cuda_rng_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        bootstrap_forward(first_batch)
    finally:
        random.setstate(python_rng_state)
        np.random.set_state(numpy_rng_state)
        torch.set_rng_state(cpu_rng_state)
        if cuda_rng_states is not None:
            torch.cuda.set_rng_state_all(cuda_rng_states)
    return itertools.chain([first_batch], data_iterator)


def _formal_v3_wandb_identity_metadata(
    service_run_id: str | None = None,
    environ: dict[str, str] | None = None,
) -> dict[str, str]:
    from scripts.formal_v3_run_yaml import RUN_FIELDS

    env = os.environ if environ is None else environ
    validation_only = env.get("FORMAL_V3_VALIDATION_ONLY", "").strip() == "1"
    record: dict[str, str] = {}
    for field in RUN_FIELDS:
        env_name = f"FORMAL_V3_{field.upper()}"
        value = env.get(env_name, "").strip()
        if not value:
            raise RuntimeError(f"{env_name} must be supplied by the run YAML")
        record[field] = value

    downstream_fields = {
        "WANDB_ENTITY": "wandb_entity",
        "WANDB_GROUP": "wandb_group",
        "WANDB_JOB_TYPE": "wandb_job_type",
        "WANDB_NAME": "wandb_display_name",
        "WANDB_PROJECT": "wandb_project",
    }
    for env_name, field in downstream_fields.items():
        if env.get(env_name, "").strip() != record[field]:
            raise RuntimeError(f"{env_name} must equal FORMAL_V3_{field.upper()}")

    requested_service_run_id = env.get("WANDB_RUN_ID", "").strip()
    if not requested_service_run_id:
        raise RuntimeError("WANDB_RUN_ID must supply the W&B service run identity")
    if (
        record["execution_mode"] == "formal"
        and requested_service_run_id == record["wandb_configured_run_id"]
        and not validation_only
    ):
        raise RuntimeError(
            "formal WANDB_RUN_ID must differ from the canonical configured run ID"
        )
    if service_run_id is not None and str(service_run_id) != requested_service_run_id:
        raise RuntimeError("W&B service run ID readback must equal requested WANDB_RUN_ID")

    resolved_paths = {
        "output_root": env.get("WORKFLOW_EXPERIMENT_OUTPUT_ROOT", "").rstrip("/"),
        "checkpoint_root": env.get("WORKFLOW_OUTPUT_WEIGHT_ROOT", "").rstrip("/"),
        "log_root": env.get("WORKFLOW_LOG_ROOT", "").rstrip("/"),
        "metric_output_root": env.get("WORKFLOW_METRIC_OUTPUT_ROOT", "").rstrip("/"),
        "wandb_dir": env.get("WANDB_DIR", "").rstrip("/"),
    }
    path_fields = {
        "output_root": "output_leaf",
        "checkpoint_root": "checkpoint_leaf",
        "log_root": "log_basename",
        "metric_output_root": "metrics_basename",
        "wandb_dir": "wandb_dir_leaf",
    }
    for path_name, field in path_fields.items():
        path_value = resolved_paths[path_name]
        if not path_value or os.path.basename(path_value) != record[field]:
            raise RuntimeError(f"resolved {path_name} leaf must equal FORMAL_V3_{field.upper()}")

    manifest_basename = record["manifest_basename"]
    manifest_path = env.get("FORMAL_V3_RUN_MANIFEST_PATH", "").strip()
    expected_manifest_path = os.path.join(
        resolved_paths["metric_output_root"], f"{manifest_basename}.json"
    )
    if manifest_path != expected_manifest_path:
        raise RuntimeError(
            f"FORMAL_V3_RUN_MANIFEST_PATH must equal {expected_manifest_path!r}, got {manifest_path!r}"
        )

    metadata = {f"formal_v3_{field}": value for field, value in record.items()}
    metadata.update(
        {
            **{f"formal_v3_{name}": value for name, value in resolved_paths.items()},
            "formal_v3_manifest_path": manifest_path,
            "wandb_actual_mode": env.get("WANDB_MODE", "").strip(),
            "wandb_configured_run_id": record["wandb_configured_run_id"],
            "wandb_online_check": env.get("FORMAL_V3_WANDB_ONLINE_CHECK", "").strip(),
            "wandb_service_run_id": requested_service_run_id,
            "formal_v3_validation_only": "1" if validation_only else "0",
        }
    )
    if validation_only:
        validation_fields = (
            "source_training_run_identity",
            "source_checkpoint_path",
            "source_checkpoint_step",
            "validation_evaluator_semantic_hash",
            "validation_tokenizer_digest",
            "validation_d003_manifest_sha256",
            "validation_precision",
            "validation_sequence_length",
            "validation_gpu_uuid_allocation",
            "validation_timestamp_utc",
            "validation_target_tokens",
            "validation_batch_size",
            "validation_gpu_count",
            "validation_data_files_path",
        )
        validation_metadata: dict[str, str] = {}
        for field in validation_fields:
            env_name = f"FORMAL_V3_{field.upper()}"
            value = env.get(env_name, "").strip()
            if not value:
                raise RuntimeError(f"{env_name} is required for validation-only identity")
            validation_metadata[field] = value

        checkpoint_path = validation_metadata["source_checkpoint_path"]
        checkpoint_step = validation_metadata["source_checkpoint_step"]
        if (
            not os.path.isabs(checkpoint_path)
            or os.path.basename(checkpoint_path) != f"step-{checkpoint_step}"
            or not checkpoint_step.isdecimal()
        ):
            raise RuntimeError(
                "FORMAL_V3_SOURCE_CHECKPOINT_PATH must be an absolute step directory "
                "matching FORMAL_V3_SOURCE_CHECKPOINT_STEP"
            )
        for field in (
            "validation_evaluator_semantic_hash",
            "validation_tokenizer_digest",
            "validation_d003_manifest_sha256",
        ):
            if re.fullmatch(r"[0-9a-f]{64}", validation_metadata[field]) is None:
                raise RuntimeError(f"FORMAL_V3_{field.upper()} must be a lowercase SHA256")
        if validation_metadata["validation_precision"] != "bfloat16":
            raise RuntimeError("FORMAL_V3_VALIDATION_PRECISION must be bfloat16")
        if validation_metadata["validation_sequence_length"] != "4096":
            raise RuntimeError("FORMAL_V3_VALIDATION_SEQUENCE_LENGTH must be 4096")
        for field in (
            "validation_sequence_length",
            "validation_target_tokens",
            "validation_batch_size",
            "validation_gpu_count",
        ):
            if not validation_metadata[field].isdecimal() or int(validation_metadata[field]) <= 0:
                raise RuntimeError(f"FORMAL_V3_{field.upper()} must be a positive integer")
        gpu_uuids = [
            value.strip()
            for value in validation_metadata["validation_gpu_uuid_allocation"].split(",")
        ]
        if (
            len(gpu_uuids) != int(validation_metadata["validation_gpu_count"])
            or any(not value.startswith("GPU-") for value in gpu_uuids)
        ):
            raise RuntimeError(
                "FORMAL_V3_VALIDATION_GPU_UUID_ALLOCATION must contain one GPU UUID per GPU"
            )
        try:
            datetime.strptime(
                validation_metadata["validation_timestamp_utc"], "%Y-%m-%dT%H:%M:%SZ"
            )
        except ValueError as exc:
            raise RuntimeError(
                "FORMAL_V3_VALIDATION_TIMESTAMP_UTC must be a valid UTC ISO timestamp"
            ) from exc
        compact_timestamp = validation_metadata["validation_timestamp_utc"].replace(
            "-", ""
        ).replace(":", "")
        if not record["experiment_identity"].endswith(f"-{compact_timestamp}"):
            raise RuntimeError(
                "FORMAL_V3_VALIDATION_TIMESTAMP_UTC must match the validation identity suffix"
            )
        if not os.path.isabs(validation_metadata["validation_data_files_path"]):
            raise RuntimeError("FORMAL_V3_VALIDATION_DATA_FILES_PATH must be absolute")
        metadata.update(validation_metadata)
    return metadata


def _write_formal_v3_run_manifest(metadata: dict[str, str]) -> None:
    manifest_path = metadata["formal_v3_manifest_path"]
    os.makedirs(os.path.dirname(manifest_path), exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, sort_keys=True)
        handle.write("\n")

    with open(manifest_path, "r", encoding="utf-8") as handle:
        persisted = json.load(handle)
    if persisted != metadata:
        raise RuntimeError(f"FORMAL_V3_RUN_MANIFEST_PATH readback mismatch for {manifest_path!r}")


class _FormalV3ResilientWandBLogger:
    def __init__(self, log_dir: str, job_config: JobConfig, tag: str | None = None):
        import wandb
        from wandb.errors import CommError, UsageError

        self.wandb = wandb
        self.tag = tag
        os.makedirs(log_dir, exist_ok=True)
        contract_enabled = os.environ.get("FORMAL_V3_WANDB_CONTRACT", "").strip().lower() in {
            "1",
            "true",
            "yes",
        }
        if not contract_enabled:
            raise RuntimeError("FORMAL_V3_WANDB_CONTRACT must enable the Formal V3 logger")
        identity_metadata = _formal_v3_wandb_identity_metadata()
        init_dir = identity_metadata["formal_v3_wandb_dir"]
        os.makedirs(init_dir, exist_ok=True)
        init_kwargs = {
            "entity": identity_metadata["formal_v3_wandb_entity"],
            "project": identity_metadata["formal_v3_wandb_project"],
            "id": identity_metadata["wandb_service_run_id"],
            "group": identity_metadata["formal_v3_wandb_group"],
            "dir": init_dir,
            "config": job_config.to_dict(),
        }
        if os.environ.get("WANDB_NAME"):
            init_kwargs["name"] = os.environ["WANDB_NAME"]
        if os.environ.get("WANDB_JOB_TYPE"):
            init_kwargs["job_type"] = os.environ["WANDB_JOB_TYPE"]
        apply_i002_wandb_resume_settings(init_kwargs)
        mode = os.environ.get("WANDB_MODE", "").strip().lower()
        if mode not in {"online", "offline"}:
            raise RuntimeError(f"WANDB_MODE must be online or offline, got {mode!r}")
        online_check = os.environ.get("FORMAL_V3_WANDB_ONLINE_CHECK", "").strip()
        execution_mode = identity_metadata["formal_v3_execution_mode"]
        validation_only = identity_metadata["formal_v3_validation_only"] == "1"
        if validation_only:
            if mode != "offline" or online_check != "not_applicable_validation_only":
                raise RuntimeError(
                    "Formal V3 validation-only W&B must be syncable offline"
                )
        elif execution_mode == "smoke":
            if mode != "offline" or online_check != "not_applicable_nonformal_offline":
                raise RuntimeError("Formal V3 smoke W&B must be syncable offline")
        elif execution_mode == "formal":
            if mode != "online" or online_check != "passed":
                raise RuntimeError("Formal V3 formal W&B must remain online")
        else:
            raise RuntimeError(f"unsupported Formal V3 execution mode: {execution_mode!r}")

        try:
            self.wandb.init(**init_kwargs, mode=mode)
        except (CommError, UsageError) as exc:
            if execution_mode == "formal":
                raise RuntimeError(
                    "Formal V3 formal W&B must remain online; initialization failed"
                ) from exc
            raise
        logger.info(
            "WandB logging enabled for %s/%s group=%s",
            identity_metadata["formal_v3_wandb_entity"],
            identity_metadata["formal_v3_wandb_project"],
            identity_metadata["formal_v3_wandb_group"],
        )
        service_run_id = getattr(self.wandb.run, "id", "")
        self.formal_v3_run_metadata = _formal_v3_wandb_identity_metadata(
            service_run_id=service_run_id,
            environ={
                **os.environ,
                "WANDB_RUN_ID": identity_metadata["wandb_service_run_id"],
            },
        )
        _write_formal_v3_run_manifest(self.formal_v3_run_metadata)
        if self.wandb.run is not None:
            self.wandb.run.config.update(
                {"formal_v3_run_identity": self.formal_v3_run_metadata},
                allow_val_change=True,
            )

    def log(self, metrics: dict, step: int) -> None:
        wandb_metrics = {
            (k if self.tag is None else f"{self.tag}/{k}"): v
            for k, v in metrics.items()
        }
        self.wandb.log(wandb_metrics, step=step)

    def close(self) -> None:
        if self.wandb.run is not None:
            self.wandb.finish()


def _prepare_formal_v3_wandb_contract(job_config: JobConfig) -> None:
    if os.environ.get("FORMAL_V3_WANDB_CONTRACT", "").strip().lower() not in {
        "1",
        "true",
        "yes",
    }:
        return
    if not getattr(job_config.metrics, "enable_wandb", False):
        return
    _formal_v3_wandb_identity_metadata()
    if os.environ.get("WANDB_MODE", "").strip().lower() == "disabled":
        raise RuntimeError("WANDB_MODE=disabled is forbidden for this workflow")
    titan_metrics.WandBLogger = _FormalV3ResilientWandBLogger


def _require_formal_v3_wandb_logger(
    metric_processor, job_config: JobConfig, parallel_dims: ParallelDims
) -> None:
    if os.environ.get("FORMAL_V3_WANDB_CONTRACT", "").strip().lower() not in {
        "1",
        "true",
        "yes",
    }:
        return
    if os.environ.get("FORMAL_V3_EXECUTION_MODE", "").strip() != "formal":
        return
    if not getattr(job_config.metrics, "enable_wandb", False):
        return
    should_log = getattr(job_config.metrics, "save_for_all_ranks", False) or (
        torch.distributed.get_rank()
        == titan_metrics._get_metrics_rank(parallel_dims, job_config)
    )
    if should_log and not isinstance(
        metric_processor.logger, _FormalV3ResilientWandBLogger
    ):
        raise RuntimeError("Formal V3 online W&B logger initialization failed closed")


def _get_peak_flops_no_fallback(device_name: str) -> float:
    """Return peak FLOPS for known devices without Torchtitan's unknown-device fallback."""
    normalized = device_name.upper()
    if "A800" in normalized:
        # NVIDIA A800 SXM4 uses the same BF16 tensor-core peak as A100 SXM4 for
        # this MFU calculation, but it is named explicitly to avoid fallback logs.
        return 312e12
    return _TORCHTITAN_GET_PEAK_FLOPS(device_name)


_TORCHTITAN_GET_PEAK_FLOPS = utils.get_peak_flops
utils.get_peak_flops = _get_peak_flops_no_fallback


def build_tokenizer(job_config: JobConfig) -> AutoTokenizer:
    return AutoTokenizer.from_pretrained(job_config.model.tokenizer_path)


register_train_spec(
    TrainSpec(
        name="fla",
        cls=AutoModelForCausalLM,
        config=AutoConfig,
        parallelize_fn=parallelize_fla,
        pipelining_fn=pipeline_fla,
        build_optimizers_fn=build_optimizers,
        build_lr_schedulers_fn=build_lr_schedulers,
        build_dataloader_fn=build_dataloader,
        build_tokenizer_fn=build_tokenizer,
        build_loss_fn=build_cross_entropy_loss,
    )
)


# ============================================================
# Checkpoint trigger mechanism
# ============================================================
# To trigger an immediate checkpoint save during training:
#   touch /tmp/flame_save_checkpoint
# Or send SIGUSR1 to rank 0 process:
#   kill -SIGUSR1 <pid>
# ============================================================
_CHECKPOINT_TRIGGER_FILE = "/tmp/flame_save_checkpoint"
_force_save_checkpoint = False
# Used by _check_save_trigger() to ignore stale trigger files left on /tmp by
# previous jobs on the same node. Set at module import time, well before the
# training loop is reached.
_PROCESS_START_TIME = time.time()


def _sigusr1_handler(signum, frame):
    """Handle SIGUSR1 signal to trigger immediate checkpoint save."""
    global _force_save_checkpoint
    _force_save_checkpoint = True
    logger.info("[SIGNAL] Received SIGUSR1 - will save checkpoint at next step")


def _check_save_trigger() -> bool:
    """Check if an external trigger requests immediate checkpoint save.
    Returns True if a trigger is detected (signal or trigger file).
    """
    global _force_save_checkpoint

    # Check signal flag
    if _force_save_checkpoint:
        _force_save_checkpoint = False
        logger.info("[TRIGGER] Checkpoint save triggered by SIGUSR1 signal")
        return True

    # Check trigger file. We only honour the trigger if it was modified AFTER
    # this Python process started -- otherwise a stale file left on /tmp by a
    # previous job on the same node would silently force a step-1 save (which
    # in turn can hit DCP optim-state edge cases like KeyError in
    # _get_optim_state_dict on the first checkpoint).
    if os.path.exists(_CHECKPOINT_TRIGGER_FILE):
        try:
            file_mtime = os.path.getmtime(_CHECKPOINT_TRIGGER_FILE)
            is_stale = file_mtime < _PROCESS_START_TIME
        except OSError:
            is_stale = False
        try:
            os.remove(_CHECKPOINT_TRIGGER_FILE)
        except OSError:
            pass
        if is_stale:
            logger.warning(
                "[TRIGGER] Ignored stale checkpoint trigger file at %s "
                "(mtime predates this process); removed it.",
                _CHECKPOINT_TRIGGER_FILE,
            )
            return False
        logger.info("[TRIGGER] Checkpoint save triggered by trigger file")
        return True

    return False


def _aggregate_custom_metrics(
    custom_metric_accumulators: dict,
    parallel_dims,
    world_mesh,
    device,
    keep_per_layer_router_bias: bool = False,
    prefix: str = "",
) -> dict:
    """Aggregate per-layer custom metrics into summary metrics + loss extras.

    Mirrors the logic that was previously inlined in the train log path: reduces
    per-step values, all-reduces across DP ranks, then collapses per-layer keys
    (pes/layer_NN, routing_var_*/layer_NN, formal-v1 MaxVio layer keys, etc.)
    into summary statistics (mean/min/max). Formal-v1 MaxVio keeps both the
    scoped cross-layer mean and ``*_per_layer/layer_NN`` keys for W&B. Returns a
    flat dict ready to be passed as ``extra_metrics`` to the metric logger (the
    train path merges the result with its own loss/* extras).

    All output keys are prepended with ``prefix`` (e.g. "val/" for the post-train
    validation pass; "" for normal train logging).
    """
    out: dict = {}
    if not custom_metric_accumulators:
        return out

    aggregated: dict[str, float] = {}
    for key, values in custom_metric_accumulators.items():
        if not values:
            continue
        if key.startswith(_FORMAL_V1_LAST_VALUE_LAYER_PREFIXES):
            metric_value = values[-1]
        else:
            metric_value = sum(values) / len(values)
        if (
            parallel_dims.dp_replicate_enabled
            or parallel_dims.dp_shard_enabled
            or parallel_dims.cp_enabled
        ):
            metric_tensor = dist_utils.dist_mean(
                torch.tensor(metric_value, device=device),
                world_mesh["dp_cp"],
            )
            aggregated[key] = (
                metric_tensor.item()
                if isinstance(metric_tensor, torch.Tensor)
                else float(metric_tensor)
            )
        else:
            aggregated[key] = metric_value

    # PES per-layer -> mean/min/max + per-layer rename
    pes_layer_keys = sorted(k for k in aggregated if k.startswith("pes/layer_"))
    if pes_layer_keys:
        vals = [aggregated[k] for k in pes_layer_keys]
        aggregated["pes/mean"] = sum(vals) / len(vals)
        aggregated["pes/min"] = min(vals)
        aggregated["pes/max"] = max(vals)
        for k in pes_layer_keys:
            suffix = k.split("pes/layer_")[-1]
            aggregated[f"pes_per_layer/layer_{suffix}"] = aggregated[k]
            del aggregated[k]

    sn_layer_keys = sorted(k for k in aggregated if k.startswith("router_sn/layer_"))
    if sn_layer_keys:
        vals = [aggregated[k] for k in sn_layer_keys]
        aggregated["router_sn/mean"] = sum(vals) / len(vals)
        aggregated["router_sn/min"] = min(vals)
        aggregated["router_sn/max"] = max(vals)
        for k in sn_layer_keys:
            suffix = k.split("router_sn/layer_")[-1]
            aggregated[f"router_sn_per_layer/layer_{suffix}"] = aggregated[k]
            del aggregated[k]

    for decomp_name in ("spec", "internal_rot", "external_rot"):
        decomp_keys = sorted(
            k for k in aggregated
            if k.startswith(f"router_decomp/{decomp_name}/layer_")
        )
        if decomp_keys:
            vals = [aggregated[k] for k in decomp_keys]
            aggregated[f"router_decomp/{decomp_name}/mean"] = sum(vals) / len(vals)
            aggregated[f"router_decomp/{decomp_name}/min"] = min(vals)
            aggregated[f"router_decomp/{decomp_name}/max"] = max(vals)
            for k in decomp_keys:
                suffix = k.split(f"router_decomp/{decomp_name}/layer_")[-1]
                aggregated[f"router_decomp_per_layer/{decomp_name}/layer_{suffix}"] = aggregated[k]
                del aggregated[k]

    cond_layer_keys = sorted(k for k in aggregated if k.startswith("router_cond/layer_"))
    if cond_layer_keys:
        vals = [aggregated[k] for k in cond_layer_keys]
        aggregated["router_cond/mean"] = sum(vals) / len(vals)
        aggregated["router_cond/min"] = min(vals)
        aggregated["router_cond/max"] = max(vals)
        for k in cond_layer_keys:
            suffix = k.split("router_cond/layer_")[-1]
            aggregated[f"router_cond_per_layer/layer_{suffix}"] = aggregated[k]
            del aggregated[k]

    gap_layer_keys = sorted(k for k in aggregated if k.startswith("router_top2_gap/layer_"))
    if gap_layer_keys:
        vals = [aggregated[k] for k in gap_layer_keys]
        aggregated["router_top2_gap/mean"] = sum(vals) / len(vals)
        aggregated["router_top2_gap/min"] = min(vals)
        aggregated["router_top2_gap/max"] = max(vals)
        for k in gap_layer_keys:
            suffix = k.split("router_top2_gap/layer_")[-1]
            aggregated[f"router_top2_gap_per_layer/layer_{suffix}"] = aggregated[k]
            del aggregated[k]

    for qk_prefix in ("query_sn", "key_sn"):
        qk_layer_keys = sorted(
            k for k in aggregated if k.startswith(f"{qk_prefix}/layer_")
        )
        if qk_layer_keys:
            vals = [aggregated[k] for k in qk_layer_keys]
            aggregated[f"{qk_prefix}/mean"] = sum(vals) / len(vals)
            aggregated[f"{qk_prefix}/min"] = min(vals)
            aggregated[f"{qk_prefix}/max"] = max(vals)
            for k in qk_layer_keys:
                suffix = k.split(f"{qk_prefix}/layer_")[-1]
                aggregated[f"{qk_prefix}_per_layer/layer_{suffix}"] = aggregated[k]
                del aggregated[k]

    for rs_prefix in (
        "functional_router_weight_similarity",
        "geometric_router_direction_similarity",
    ):
        rs_layer_keys = sorted(
            k for k in aggregated if k.startswith(f"{rs_prefix}/layer_")
        )
        if rs_layer_keys:
            vals = [aggregated[k] for k in rs_layer_keys]
            aggregated[f"{rs_prefix}/mean"] = sum(vals) / len(vals)
            aggregated[f"{rs_prefix}/min"] = min(vals)
            aggregated[f"{rs_prefix}/max"] = max(vals)
            aggregated["router_sim/mean"] = aggregated[f"{rs_prefix}/mean"]
            aggregated["router_sim/min"] = aggregated[f"{rs_prefix}/min"]
            aggregated["router_sim/max"] = aggregated[f"{rs_prefix}/max"]
            for k in rs_layer_keys:
                suffix = k.split(f"{rs_prefix}/layer_")[-1]
                aggregated[f"{rs_prefix}_per_layer/layer_{suffix}"] = aggregated[k]
                aggregated[f"router_sim_per_layer/layer_{suffix}"] = aggregated[k]
                del aggregated[k]

    for stat_name in ("mean", "std", "min", "max"):
        bias_layer_keys = sorted(
            k for k in aggregated if k.startswith(f"router_bias/{stat_name}/layer_")
        )
        if bias_layer_keys:
            vals = [aggregated[k] for k in bias_layer_keys]
            aggregated[f"router_bias/{stat_name}"] = sum(vals) / len(vals)
            if not keep_per_layer_router_bias:
                for k in bias_layer_keys:
                    del aggregated[k]

    for rv_prefix in ("routing_var_batch", "routing_var_global"):
        rv_layer_keys = sorted(
            k for k in aggregated if k.startswith(f"{rv_prefix}/layer_")
        )
        if rv_layer_keys:
            vals = [aggregated[k] for k in rv_layer_keys]
            aggregated[f"{rv_prefix}/mean"] = sum(vals) / len(vals)
            aggregated[f"{rv_prefix}/min"] = min(vals)
            aggregated[f"{rv_prefix}/max"] = max(vals)
            for k in rv_layer_keys:
                suffix = k.split(f"{rv_prefix}/layer_")[-1]
                aggregated[f"{rv_prefix}_per_layer/layer_{suffix}"] = aggregated[k]
                del aggregated[k]

    for geo_name in ("load_cv", "centroid_momentum"):
        geo_prefix = f"geo_router/{geo_name}"
        geo_layer_keys = sorted(
            k for k in aggregated if k.startswith(f"{geo_prefix}/layer_")
        )
        if geo_layer_keys:
            vals = [aggregated[k] for k in geo_layer_keys]
            aggregated[geo_prefix] = sum(vals) / len(vals)
            aggregated[f"{geo_prefix}/min"] = min(vals)
            aggregated[f"{geo_prefix}/max"] = max(vals)
            for k in geo_layer_keys:
                suffix = k.split(f"{geo_prefix}/layer_")[-1]
                aggregated[f"geo_router/{geo_name}_per_layer/layer_{suffix}"] = aggregated[k]
                del aggregated[k]

    ed_rv_keys = sorted(
        k for k in aggregated if k.startswith("expert_div/rv_loss/layer_")
    )
    if ed_rv_keys:
        vals = [aggregated[k] for k in ed_rv_keys]
        out["loss/rv_loss"] = sum(vals) / len(vals)
        for k in ed_rv_keys:
            del aggregated[k]

    ed_orth_keys = sorted(
        k for k in aggregated if k.startswith("expert_div/orth_loss/layer_")
    )
    if ed_orth_keys:
        vals = [aggregated[k] for k in ed_orth_keys]
        out["loss/expert_orth_loss"] = sum(vals) / len(vals)
        for k in ed_orth_keys:
            del aggregated[k]

    for stat in ("max", "min", "std"):
        lb_keys = sorted(
            k for k in aggregated if k.startswith(f"load_balance/{stat}/layer_")
        )
        if lb_keys:
            vals = [aggregated[k] for k in lb_keys]
            aggregated[f"load_balance/{stat}"] = sum(vals) / len(vals)
            for k in lb_keys:
                del aggregated[k]

    maxvio_prefixes = (
        ("maxvio_train_history_cumulative",)
        if prefix == "val/"
        else (
            "maxvio_micro_batch_mean",
            "maxvio_optimizer_batch_merged",
            "maxvio_train_history_cumulative",
        )
    )
    for mv_prefix in maxvio_prefixes:
        mv_keys = sorted(
            k for k in aggregated if k.startswith(f"{mv_prefix}/layer_")
        )
        if mv_keys:
            vals = [aggregated[k] for k in mv_keys]
            mv_output_prefix = mv_prefix
            if prefix == "val/" and mv_prefix == "maxvio_train_history_cumulative":
                mv_output_prefix = "maxvio_validation_global"
            aggregated[mv_output_prefix] = sum(vals) / len(vals)
            for k in mv_keys:
                suffix = k.split(f"{mv_prefix}/layer_")[-1]
                aggregated[f"{mv_output_prefix}_per_layer/layer_{suffix}"] = aggregated[k]
                del aggregated[k]

    if prefix == "val/":
        for k in list(aggregated):
            if k.startswith(
                (
                    "maxvio_micro_batch_mean/layer_",
                    "maxvio_optimizer_batch_merged/layer_",
                )
            ):
                del aggregated[k]

    aggregated.update(aggregate_expert_token_metrics(custom_metric_accumulators))

    # Router-health: bsr, override_rate, disagreement, and quantile-loss-free
    # bias stability diagnostics -> mean across MoE layers. ``bsr``,
    # ``override_rate``, ``bias_cosine_sim``, and ``bias_relative_mae`` also keep
    # per-layer series for W&B (disagreement stays mean-only).
    _rh_keep_per_layer = {"bsr", "override_rate", "val_override_rate", "topk_margin", "bias_cosine_sim", "bias_relative_mae"}
    for rh_name in ("bsr", "override_rate", "val_override_rate", "disagreement", "topk_margin", "bias_cosine_sim", "bias_relative_mae"):
        rh_keys = sorted(
            k for k in aggregated if k.startswith(f"router_health/{rh_name}/layer_")
        )
        if rh_keys:
            vals = [aggregated[k] for k in rh_keys]
            aggregated[f"router_health/{rh_name}"] = sum(vals) / len(vals)
            if rh_name in _rh_keep_per_layer:
                prefix_layer = f"router_health/{rh_name}/layer_"
                for k in rh_keys:
                    suffix = k.split(prefix_layer)[-1]
                    aggregated[f"router_health/{rh_name}_per_layer/layer_{suffix}"] = (
                        aggregated[k]
                    )
            for k in rh_keys:
                del aggregated[k]

    out.update(aggregated)
    if prefix:
        out = {f"{prefix}{k}": v for k, v in out.items()}
    return out


def _build_router_health_anchor_batch(
    *,
    job_config: JobConfig,
    tokenizer,
    dp_degree: int,
    dp_rank: int,
    device,
    device_type: str,
    fallback_batch=None,
) -> dict | None:
    """Construct the fixed anchor batch used by the routing-disagreement probe.

    Strategy:
      1. If --validation.data_files is set, build a small one-shot dataloader
         over the validation parquet files, pull a single batch, and randomly
         sample ``--metrics.router_health_anchor_tokens`` token positions from
         it using ``--metrics.router_health_anchor_seed``.
      2. Otherwise, fall back to the first training batch (passed in via
         ``fallback_batch``) and sample from that.

    The sampled tokens are reshaped to a single ``[1, N]`` sequence (cu_seqlens
    set accordingly), then broadcast from rank 0 to every other rank so all
    DP ranks see the same anchor tokens — essential for the per-layer
    disagreement comparison to be meaningful.

    Returns a dict with the same keys the model.forward() expects:
        ``input_ids``, ``labels``, ``position_ids``, ``cu_seqlens`` (or None).
    Returns ``None`` if neither a validation source nor a fallback batch is
    available (router-health probe is silently disabled in that case).
    """
    rank0 = torch.distributed.get_rank() == 0
    n_anchor = int(getattr(job_config.metrics, "router_health_anchor_tokens", 256))
    if n_anchor <= 0:
        return None
    seed = int(getattr(job_config.metrics, "router_health_anchor_seed", 1234))

    # ------------------------------------------------------------------
    # Step 1: rank 0 sources a raw batch (validation preferred, training
    # batch as a fallback). All other ranks construct a same-shape empty
    # tensor, then we broadcast.
    # ------------------------------------------------------------------
    src_batch = None
    used_source = "none"
    if rank0:
        if job_config.validation.data_files:
            try:
                val_dataset_path = (
                    job_config.validation.dataset or job_config.training.dataset
                )
                val_dataset_name = (
                    job_config.validation.dataset_name
                    if job_config.validation.dataset_name is not None
                    else job_config.training.dataset_name
                )
                val_dataset_split = (
                    job_config.validation.dataset_split
                    if job_config.validation.dataset_split is not None
                    else (job_config.training.dataset_split or "train")
                )
                val_data_dir = (
                    job_config.validation.data_dir
                    if job_config.validation.data_dir is not None
                    else job_config.training.data_dir
                )
                val_seq_len = (
                    job_config.validation.seq_len
                    if job_config.validation.seq_len and job_config.validation.seq_len > 0
                    else job_config.training.seq_len
                )
                raw_data_files = job_config.validation.data_files
                if getattr(job_config.training, "canonical_global_token_stream", False):
                    val_data_files = resolve_canonical_parquet_files(
                        val_dataset_path, raw_data_files
                    )
                else:
                    val_data_files = (
                        [s.strip() for s in raw_data_files.split(",") if s.strip()]
                        if isinstance(raw_data_files, str) and "," in raw_data_files
                        else raw_data_files
                    )
                # Single-rank, single-batch dataset: dp_degree=1 / rank=0 so we
                # don't fight the validation sharding -- this batch only ever
                # lives on rank 0 anyway and is broadcast below.
                anchor_dataset = build_dataset(
                    dataset=val_dataset_path,
                    dataset_name=val_dataset_name,
                    dataset_split=val_dataset_split,
                    data_dir=val_data_dir,
                    data_files=val_data_files,
                    data_probs=None,
                    streaming=True,
                    shuffle_buffer_size=1,
                    parquet_prefetch_limit=job_config.validation.parquet_prefetch_limit,
                    parquet_range_size_mb=job_config.validation.parquet_range_size_mb,
                    dp_degree=1,
                    num_workers=0,
                    seed=job_config.validation.seed,
                )
                anchor_loader = build_dataloader(
                    dataset=anchor_dataset,
                    tokenizer=tokenizer,
                    rank=0,
                    world_size=1,
                    batch_size=1,
                    seq_len=val_seq_len,
                    context_len=val_seq_len,
                    varlen=job_config.training.varlen,
                    num_workers=0,
                    pin_memory=False,
                    persistent_workers=False,
                    snapshot_every_n_steps=None,
                )
                src_batch = next(iter(anchor_loader))
                used_source = "validation"
            except Exception as exc:
                logger.warning(
                    f"[router_health] Failed to build anchor batch from validation set: "
                    f"{exc!r}. Falling back to first training batch."
                )
                src_batch = None
        if src_batch is None and fallback_batch is not None:
            src_batch = fallback_batch
            used_source = "training_fallback"

    # ------------------------------------------------------------------
    # Step 2: rank 0 carves out N anchor tokens with a fixed RNG. We pull
    # them from the *flattened* token stream of the source batch so the
    # sample is uniform across the available token budget, then reshape
    # to a single sequence of length N for the probe forward.
    # ------------------------------------------------------------------
    anchor_input_ids_t = None
    if rank0 and src_batch is not None:
        src_input_ids = src_batch["input_ids"]
        src_labels = src_batch.get("labels", None)
        flat_in = src_input_ids.reshape(-1)
        n_avail = int(flat_in.numel())
        if n_avail < 1:
            logger.warning("[router_health] Source batch has 0 tokens; disabling probe.")
            return None
        n_take = min(n_anchor, n_avail)
        gen = torch.Generator(device="cpu").manual_seed(seed)
        # Sample without replacement when possible; with replacement when N > n_avail.
        if n_take == n_avail:
            perm = torch.arange(n_avail, dtype=torch.long)
        else:
            perm = torch.randperm(n_avail, generator=gen)[:n_take]
        anchor_input_ids = flat_in[perm].to(torch.long).contiguous()
        if src_labels is not None:
            anchor_labels = src_labels.reshape(-1)[perm].to(torch.long).contiguous()
        else:
            anchor_labels = anchor_input_ids.clone()
        # Single sequence of length n_take.
        anchor_input_ids_t = anchor_input_ids.view(1, n_take)
        anchor_labels_t = anchor_labels.view(1, n_take)
        logger.info(
            f"[router_health] Anchor batch source={used_source} "
            f"n_anchor={n_take} (requested {n_anchor}, available {n_avail}) seed={seed}"
        )
    else:
        anchor_input_ids_t = None
        anchor_labels_t = None

    # ------------------------------------------------------------------
    # Step 3: Broadcast shape, then payload from rank 0 to all ranks.
    # ------------------------------------------------------------------
    has_anchor = torch.tensor(
        [1 if anchor_input_ids_t is not None else 0],
        device=device,
        dtype=torch.long,
    )
    torch.distributed.broadcast(has_anchor, src=0)
    if int(has_anchor.item()) == 0:
        return None

    if rank0:
        n_take_t = torch.tensor(
            [int(anchor_input_ids_t.shape[1])], device=device, dtype=torch.long
        )
    else:
        n_take_t = torch.empty(1, device=device, dtype=torch.long)
    torch.distributed.broadcast(n_take_t, src=0)
    n_take = int(n_take_t.item())

    if rank0:
        ids_dev = anchor_input_ids_t.to(device=device, dtype=torch.long).contiguous()
        lbl_dev = anchor_labels_t.to(device=device, dtype=torch.long).contiguous()
    else:
        ids_dev = torch.empty((1, n_take), device=device, dtype=torch.long)
        lbl_dev = torch.empty((1, n_take), device=device, dtype=torch.long)
    torch.distributed.broadcast(ids_dev, src=0)
    torch.distributed.broadcast(lbl_dev, src=0)

    position_ids = (
        torch.arange(0, n_take, device=device).unsqueeze(0).to(torch.int32)
    )
    return {
        "input_ids": ids_dev,
        "labels": lbl_dev,
        "position_ids": position_ids,
        # cu_seqlens is None: single, contiguous sequence of length n_take.
        "cu_seqlens": None,
    }


# Custom-metric key prefixes harvested from the anchor probe forward. The
# token-sampling diagnostics (PES + centroidal) and the held-out
# ``val_override_rate`` move here from the live train-step path; the
# router-weight diagnostics (router_sn / top2_gap / similarity / bias) are
# token-independent but are produced by the same ``collect_pes_metrics`` block,
# so they ride along on the probe forward too (identical values, just sourced
# here once live PES is turned off). Disagreement (when enabled) is also picked
# up from the same forward.
_ANCHOR_PROBE_PES_PREFIXES = (
    "pes/",
    "centroidal/",
    "router_sn/",
    "router_top2_gap/",
    "functional_router_weight_similarity/",
    "geometric_router_direction_similarity/",
    "router_bias/",
    "router_health/val_override_rate/layer_",
)
_ANCHOR_PROBE_DISAGREEMENT_PREFIXES = ("router_health/disagreement/layer_",)


def _reshard_model_parts_after_probe(model_parts) -> None:
    """Restore FSDP-sharded params after a no-backward metrics probe."""
    for _mp in model_parts:
        for _mod in _mp.modules():
            _reshard = getattr(_mod, "reshard", None)
            if callable(_reshard):
                try:
                    _reshard()
                except Exception:
                    pass


def _run_router_health_probe(
    *,
    model_parts,
    anchor_batch: dict,
    parallel_dims,
    world_mesh,
    device,
    device_type: str,
    train_context,
    maybe_enable_amp,
    collect_disagreement: bool = True,
    collect_pes: bool = False,
    pes_token_sample_size: int | None = None,
) -> dict[str, float]:
    """Run a no-grad forward over the fixed anchor batch and harvest diagnostics.

    A single combined probe forward can collect any of:
      * routing disagreement (``collect_disagreement``) -- per-layer Temporal
        Disagreement (fraction of each token's top-k expert set that changed)
        vs the previous probe;
      * PES + centroidal-convergence + the held-out ``val_override_rate``
        (``collect_pes``) -- the token-sampling diagnostics, measured on the
        fixed held-out anchor tokens instead of the live training micro-batch.
    (The Top-k Decision Margin ``router_health/topk_margin`` is NOT collected
    here -- it is a live per-micro-batch metric computed on the train forward,
    same as BSR / override_rate.)

    Returns a flat dict (e.g. ``{"router_health/disagreement": <mean>,
    "pes/mean": ..., "centroidal/override_rate/mean": ...,
    "router_health/val_override_rate": ...}``) ready to merge into the
    train-step ``extra_metrics_dict`` so it lands at the same W&B step as the
    surrounding loss / lr metrics.

    Side-effect-free on training state: the block forward skips ema_load /
    _step_f_k_sum / cumulative_expert_counts / RV running sums AND the geometric
    router's Lloyd/QB accumulators via the ``is_metrics_probe`` flag. The only
    in-place mutation is ``layer._disagreement_prev_topk`` when
    ``collect_disagreement`` is set.
    """
    if not anchor_batch:
        return {}
    if not (collect_disagreement or collect_pes):
        return {}

    model = model_parts[0]
    if not hasattr(model, "get_custom_metrics"):
        return {}

    # Reset the relevant forward-id gates so the layer-side dedup logic always
    # re-runs on this probe (mirrors how ``run_validation`` resets them).
    for m in model_parts:
        inner = getattr(m, "model", m)
        if collect_disagreement and hasattr(inner, "_disagreement_forward_id"):
            inner._disagreement_forward_id = 0
        if collect_pes and hasattr(inner, "_pes_forward_id"):
            inner._pes_forward_id = 0
        for module in m.modules():
            if collect_disagreement and hasattr(module, "_last_disagreement_forward_id"):
                module._last_disagreement_forward_id = None
            if collect_pes and hasattr(module, "_last_pes_forward_id"):
                module._last_pes_forward_id = None

    model_kwargs = dict(
        input_ids=anchor_batch["input_ids"],
        labels=anchor_batch["labels"],
        position_ids=anchor_batch["position_ids"],
        cu_seqlens=anchor_batch["cu_seqlens"],
        is_metrics_probe=True,
    )
    if collect_disagreement:
        model_kwargs["collect_disagreement_metrics"] = True
    if collect_pes:
        model_kwargs["collect_pes_metrics"] = True
        if pes_token_sample_size is not None:
            model_kwargs["pes_token_sample_size"] = pes_token_sample_size
        # val_override_rate is harvested from the per-layer routing read-out the
        # loss-free / geometric forward leaves in lb_metrics; request it.
        model_kwargs["collect_router_health"] = True

    # FSDP2 modules wrapped with reshard_after_forward=False (e.g. the LAST
    # transformer block in torchtitan) swap module.weight to the UNSHARDED
    # tensor during forward and rely on the BACKWARD to reshard it back. This
    # probe is a no_grad forward with no backward, so those modules are left
    # holding unsharded parameter objects -- different Python objects than the
    # sharded DTensors the optimizer captured at build time. The next
    # checkpoint.save then trips DCP's get_optimizer_state_dict with a KeyError
    # (the optimizer's param is no longer in model.named_parameters()). Reshard
    # every FSDP module after the probe, including failed probes, to restore the
    # canonical sharded params.
    try:
        with torch.no_grad():
            with train_context(None):
                # The probe is diagnostic-only; keep it out of the training AMP
                # context to avoid mixed BF16/FP32 index-put paths while leaving
                # the normal training forward unchanged.
                with torch.autocast(device_type=device_type, enabled=False):
                    _ = model(**model_kwargs)
    finally:
        _reshard_model_parts_after_probe(model_parts)

    wanted_prefixes: tuple[str, ...] = ()
    if collect_disagreement:
        wanted_prefixes += _ANCHOR_PROBE_DISAGREEMENT_PREFIXES
    if collect_pes:
        wanted_prefixes += _ANCHOR_PROBE_PES_PREFIXES

    probe_acc: dict[str, list[float]] = {}
    for m in model_parts:
        if hasattr(m, "get_custom_metrics"):
            cur = m.get_custom_metrics()
            for key, value in cur.items():
                if not key.startswith(wanted_prefixes):
                    continue
                scalar = (
                    value.detach().float().item()
                    if isinstance(value, torch.Tensor)
                    else float(value)
                )
                probe_acc.setdefault(key, []).append(scalar)
            break

    # Reuse the standard aggregator so per-layer keys collapse into their means
    # (pes/mean, centroidal/*/mean, router_health/disagreement, ...) plus the
    # *_per_layer/* series, and DP-mean across ranks.
    return _aggregate_custom_metrics(
        custom_metric_accumulators=probe_acc,
        parallel_dims=parallel_dims,
        world_mesh=world_mesh,
        device=device,
        keep_per_layer_router_bias=False,
        prefix="",
    )


@torch.no_grad()
def _reset_formal_v1_maxvio_optimizer_batch_state(model_parts) -> None:
    """Clear metric-only optimizer-batch MaxVio accumulators after each step."""
    for model_part in model_parts:
        for module in model_part.modules():
            count_sum = getattr(module, "_formal_v1_optimizer_expert_count_sum", None)
            count_n = getattr(module, "_formal_v1_optimizer_micro_batch_count", None)
            if isinstance(count_sum, torch.Tensor):
                count_sum.zero_()
            if isinstance(count_n, torch.Tensor):
                count_n.zero_()


def run_validation(
    *,
    job_config: JobConfig,
    model_parts,
    tokenizer,
    parallel_dims,
    world_mesh,
    dp_degree: int,
    dp_rank: int,
    device,
    device_type: str,
    metric_logger,
    train_state,
) -> None:
    """Post-training held-out validation pass.

    Runs the model in no_grad mode over a held-out parquet subset (specified by
    ``job_config.validation.data_files``) and logs token-weighted lm_loss,
    aux_loss, and optional MoE diagnostics (maxvio_validation_global,
    routing_var_global, pes, load_balance/* when enabled) under a "val/" W&B
    prefix.

    Implementation notes:
    - Every model part runs in evaluation mode and geometric side-state updates
      are explicitly disabled; validation never mutates live routing state.
    - Per-layer actual dispatched-assignment counts and shifted-target loss
      numerators/denominators are globally pooled before nonlinear metrics.
    - The dataloader is fresh and deterministic (single-pass, no shuffle).
    - No checkpoint is saved after the val pass.
    """
    if not (job_config.validation.enabled or job_config.validation.only):
        return
    if not job_config.validation.data_files:
        logger.warning(
            "validation.enabled is set but validation.data_files is empty; "
            "skipping validation pass."
        )
        return

    rank0 = torch.distributed.get_rank() == 0
    if rank0:
        logger.info("=" * 60)
        logger.info("Post-training validation pass starting")
        logger.info("=" * 60)

    val_dataset_path = job_config.validation.dataset or job_config.training.dataset
    val_batch_size = (
        job_config.validation.batch_size
        if job_config.validation.batch_size and job_config.validation.batch_size > 0
        else job_config.training.batch_size
    )
    val_seq_len = (
        job_config.validation.seq_len
        if job_config.validation.seq_len and job_config.validation.seq_len > 0
        else job_config.training.seq_len
    )
    val_target_tokens = int(job_config.validation.tokens)

    if rank0:
        logger.info(
            f"  validation.dataset       = {val_dataset_path}\n"
            f"  validation.data_files    = {job_config.validation.data_files}\n"
            f"  validation.tokens        = {val_target_tokens:,}\n"
            f"  validation.batch_size    = {val_batch_size}\n"
            f"  validation.seq_len       = {val_seq_len}\n"
            f"  validation.enable_pes    = {job_config.validation.enable_pes} "
            f"(sample_size={job_config.validation.pes_token_sample_size})\n"
            f"  validation.enable_rv     = {job_config.validation.enable_routing_variance}\n"
            f"  validation.enable_lb     = {job_config.validation.enable_load_balance}"
        )

    # build_dataset forwards data_files directly to HF load_dataset which
    # expects a list (or single str) — not a comma-separated string. Split it
    # here so the caller can pass the convenient comma-separated form.
    raw_data_files = job_config.validation.data_files
    val_data_files = (
        [s.strip() for s in raw_data_files.split(",") if s.strip()]
        if isinstance(raw_data_files, str) and "," in raw_data_files
        else raw_data_files
    )

    val_dataloader = build_canonical_global_dataloader(
        dataset_root=val_dataset_path,
        tokenizer=tokenizer,
        rank=dp_rank,
        world_size=dp_degree,
        batch_size=val_batch_size,
        seq_len=val_seq_len,
        context_len=val_seq_len,
        data_files=val_data_files,
        tokenizer_path=job_config.model.tokenizer_path,
        seed=job_config.validation.seed,
        num_workers=job_config.validation.num_workers,
        pin_memory=job_config.training.pin_memory,
        persistent_workers=False,
        snapshot_every_n_steps=None,
        runtime_shuffle=False,
        resume_from_environment=False,
    )
    original_training_modes = [part.training for part in model_parts]
    for part in model_parts:
        part.eval()
    state_hash_before = _formal_v3_validation_state_hash(model_parts)

    custom_metric_accumulators: dict[str, list[float]] = {}
    total_loss_weighted = 0.0
    total_aux_loss_weighted = 0.0
    total_tokens_local = 0
    layer_expert_counts_local: dict[int, torch.Tensor] = {}
    layer_routed_tokens_local: dict[int, int] = {}
    layer_top_k: dict[int, int] = {}
    layer_routing_sum_local: dict[int, torch.Tensor] = {}
    layer_routing_sq_sum_local: dict[int, torch.Tensor] = {}
    layer_routing_count_local: dict[int, int] = {}
    model_config = model_parts[0].config
    validation_num_layers = int(model_config.num_hidden_layers)
    validation_num_experts = int(model_config.num_experts)
    validation_top_k = int(model_config.num_experts_per_tok)
    n_batches = 0
    val_iter = iter(val_dataloader)
    enable_pes = bool(job_config.validation.enable_pes)
    enable_rv = bool(job_config.validation.enable_routing_variance)
    enable_load_balance = bool(job_config.validation.enable_load_balance)
    forward_id = 0

    # Estimate target tokens per DP rank (we stop once we've seen enough
    # tokens locally; target_tokens is the global figure).
    target_tokens_per_rank = max(1, val_target_tokens // max(1, dp_degree))

    train_context = dist_utils.get_train_context(
        parallel_dims.loss_parallel_enabled,
        job_config.experimental.enable_compiled_autograd,
    )
    maybe_enable_amp = dist_utils.maybe_enable_amp(
        parallel_dims,
        job_config.training.mixed_precision_param,
        device_type,
    )

    val_loop_start = time.perf_counter()
    try:
        with torch.no_grad():
            while total_tokens_local < target_tokens_per_rank:
                try:
                    batch = next(val_iter)
                except StopIteration:
                    if rank0:
                        logger.info(
                            f"  [val] dataloader exhausted at batch {n_batches} "
                            f"({total_tokens_local:,} local tokens); stopping early."
                        )
                    break

                input_ids = batch["input_ids"].to(device_type)
                labels = batch["labels"].to(device_type)
                cu_seqlens = (
                    batch["cu_seqlens"].to(device_type) if "cu_seqlens" in batch else None
                )
                if cu_seqlens is not None:
                    position_ids = prepare_position_ids(cu_seqlens).to(torch.int32)
                else:
                    position_ids = (
                        torch.arange(0, input_ids.shape[1], device=device_type)
                        .repeat(input_ids.shape[0], 1)
                        .to(torch.int32)
                    )

                model_kwargs = dict(
                    input_ids=input_ids,
                    labels=labels,
                    position_ids=position_ids,
                    cu_seqlens=cu_seqlens,
                    freeze_routing_state=True,
                    is_metrics_probe=True,
                    validation_fused_linear_ce=True,
                )
                validation_assignment_counts = torch.full(
                    (validation_num_layers, validation_num_experts),
                    -1,
                    device=device,
                    dtype=torch.int64,
                )
                model_kwargs["validation_assignment_counts"] = (
                    validation_assignment_counts
                )
                if enable_pes:
                    model_kwargs["collect_pes_metrics"] = True
                    model_kwargs["pes_token_sample_size"] = (
                        job_config.validation.pes_token_sample_size
                    )
                    forward_id += 1
                    model_kwargs["pes_forward_id"] = forward_id
                if enable_rv:
                    model_kwargs["collect_rv_metrics"] = True
                    model_kwargs["rv_forward_id"] = forward_id if enable_pes else (forward_id + 1)
                    if not enable_pes:
                        forward_id += 1
                if enable_load_balance:
                    model_kwargs["collect_load_balance_metrics"] = True

                with train_context(None):
                    with maybe_enable_amp:
                        output = model_parts[0](**model_kwargs)
                batch_routing_variance = (
                    model_parts[0].get_validation_routing_moments()
                )

                n_tokens_batch = _formal_v3_shifted_target_count(labels)
                if n_tokens_batch == 0:
                    continue

                missing_routing_moment_layers = sorted(
                    set(range(validation_num_layers)).difference(
                        batch_routing_variance
                    )
                )
                if missing_routing_moment_layers:
                    raise RuntimeError(
                        "frozen validation did not collect routing moments for "
                        f"layers {missing_routing_moment_layers}"
                    )

                if output.lm_loss is None:
                    raise RuntimeError("validation model output did not expose LM-only loss")
                loss_value = float(output.lm_loss.detach().item())
                total_loss_weighted += loss_value * n_tokens_batch
                total_tokens_local += n_tokens_batch

                aux_loss = getattr(output, "aux_loss", None)
                if aux_loss is not None:
                    total_aux_loss_weighted += float(aux_loss.detach().item()) * n_tokens_batch

                missing_assignment_layers = torch.nonzero(
                    (validation_assignment_counts < 0).any(dim=1), as_tuple=False
                ).flatten()
                if missing_assignment_layers.numel() != 0:
                    raise RuntimeError(
                        "frozen validation did not collect routed-expert assignments "
                        f"for layers {missing_assignment_layers.tolist()}"
                    )

                for layer_idx, counts in enumerate(validation_assignment_counts):
                    assignment_total = int(counts.sum().item())
                    if assignment_total % validation_top_k != 0:
                        raise RuntimeError(
                            "validation assignment count does not conserve Top-K for "
                            f"layer {layer_idx}: {assignment_total} assignments, "
                            f"Top-K {validation_top_k}"
                        )
                    routed_tokens = assignment_total // validation_top_k
                    top_k = validation_top_k
                    if layer_idx not in layer_expert_counts_local:
                        layer_expert_counts_local[layer_idx] = torch.zeros_like(
                            counts, dtype=torch.int64
                        )
                        layer_routed_tokens_local[layer_idx] = 0
                        layer_top_k[layer_idx] = int(top_k)
                    layer_expert_counts_local[layer_idx].add_(counts.to(torch.int64))
                    layer_routed_tokens_local[layer_idx] += int(routed_tokens)
                    if layer_top_k[layer_idx] != int(top_k):
                        raise RuntimeError(f"validation Top-K changed for layer {layer_idx}")

                for layer_idx, (score_sum, score_sq_sum, score_count) in (
                    batch_routing_variance.items()
                ):
                    if layer_idx not in layer_routing_sum_local:
                        layer_routing_sum_local[layer_idx] = torch.zeros_like(
                            score_sum, dtype=torch.float64
                        )
                        layer_routing_sq_sum_local[layer_idx] = torch.zeros_like(
                            score_sq_sum, dtype=torch.float64
                        )
                        layer_routing_count_local[layer_idx] = 0
                    layer_routing_sum_local[layer_idx].add_(score_sum.to(torch.float64))
                    layer_routing_sq_sum_local[layer_idx].add_(
                        score_sq_sum.to(torch.float64)
                    )
                    layer_routing_count_local[layer_idx] += int(score_count)

                # Per-layer custom metrics for this batch.
                for m in model_parts:
                    if hasattr(m, "get_custom_metrics"):
                        cur = m.get_custom_metrics()
                        for key, value in cur.items():
                            scalar = (
                                value.detach().float().item()
                                if isinstance(value, torch.Tensor)
                                else float(value)
                            )
                            custom_metric_accumulators.setdefault(key, []).append(scalar)
                        break

                n_batches += 1
                if rank0 and n_batches % 10 == 0:
                    logger.info(
                        f"  [val] batch={n_batches} local_tokens={total_tokens_local:,}"
                        f"/{target_tokens_per_rank:,} loss={loss_value:.4f}"
                    )

        # Token-weighted lm_loss / aux_loss aggregated across DP ranks.
        any_dp = (
            parallel_dims.dp_replicate_enabled
            or parallel_dims.dp_shard_enabled
            or parallel_dims.cp_enabled
        )
        if any_dp:
            tot_loss_t = torch.tensor(total_loss_weighted, device=device, dtype=torch.float64)
            tot_aux_t = torch.tensor(total_aux_loss_weighted, device=device, dtype=torch.float64)
            tot_tokens_t = torch.tensor(total_tokens_local, device=device, dtype=torch.float64)
            torch.distributed.all_reduce(
                tot_loss_t, op=torch.distributed.ReduceOp.SUM, group=world_mesh["dp_cp"].get_group()
            )
            torch.distributed.all_reduce(
                tot_aux_t, op=torch.distributed.ReduceOp.SUM, group=world_mesh["dp_cp"].get_group()
            )
            torch.distributed.all_reduce(
                tot_tokens_t, op=torch.distributed.ReduceOp.SUM, group=world_mesh["dp_cp"].get_group()
            )
            global_loss_sum = float(tot_loss_t.item())
            global_tokens = int(tot_tokens_t.item())
            global_lm_loss = global_loss_sum / max(1, global_tokens)
            global_aux_loss = float(tot_aux_t.item()) / max(1, global_tokens)
        else:
            global_loss_sum = float(total_loss_weighted)
            global_tokens = int(total_tokens_local)
            global_lm_loss = global_loss_sum / max(1, global_tokens)
            global_aux_loss = total_aux_loss_weighted / max(1, global_tokens)

        sorted_layers = sorted(layer_expert_counts_local)
        pooled_counts: list[torch.Tensor] = []
        pooled_routed_tokens: list[int] = []
        pooled_top_k: list[int] = []
        pooled_routing_variance: dict[int, float] = {}
        for layer_idx in sorted_layers:
            counts = layer_expert_counts_local[layer_idx]
            routed_tokens = torch.tensor(
                layer_routed_tokens_local[layer_idx], device=device, dtype=torch.int64
            )
            if any_dp:
                torch.distributed.all_reduce(
                    counts,
                    op=torch.distributed.ReduceOp.SUM,
                    group=world_mesh["dp_cp"].get_group(),
                )
                torch.distributed.all_reduce(
                    routed_tokens,
                    op=torch.distributed.ReduceOp.SUM,
                    group=world_mesh["dp_cp"].get_group(),
                )
            pooled_counts.append(counts)
            pooled_routed_tokens.append(int(routed_tokens.item()))
            pooled_top_k.append(layer_top_k[layer_idx])

        for layer_idx in sorted(layer_routing_sum_local):
            score_sum = layer_routing_sum_local[layer_idx]
            score_sq_sum = layer_routing_sq_sum_local[layer_idx]
            score_count = torch.tensor(
                layer_routing_count_local[layer_idx], device=device, dtype=torch.int64
            )
            if any_dp:
                for tensor in (score_sum, score_sq_sum, score_count):
                    torch.distributed.all_reduce(
                        tensor,
                        op=torch.distributed.ReduceOp.SUM,
                        group=world_mesh["dp_cp"].get_group(),
                    )
            count = int(score_count.item())
            if count > 0:
                mean = score_sum / count
                variance = (score_sq_sum / count - mean * mean).clamp_min(0.0)
                pooled_routing_variance[layer_idx] = float(variance.mean().item())

        if not pooled_counts:
            raise RuntimeError("frozen validation collected no routed-expert assignments")

        frozen_metrics = _formal_v3_finalize_validation_metrics(
            loss_sum=global_loss_sum,
            target_count=global_tokens,
            layer_expert_counts=pooled_counts,
            layer_routed_tokens=pooled_routed_tokens,
            layer_top_k=pooled_top_k,
        )
        diagnostics = _aggregate_custom_metrics(
            custom_metric_accumulators=custom_metric_accumulators,
            parallel_dims=parallel_dims,
            world_mesh=world_mesh,
            device=device,
            keep_per_layer_router_bias=False,
            prefix="val/",
        )
        val_extras = {
            key: value
            for key, value in diagnostics.items()
            if not key.startswith(("val/maxvio", "val/routing_var_"))
        }
        val_extras.update(
            {f"val/{key}": value for key, value in frozen_metrics.items()}
        )
        val_extras["val/loss_numerator"] = global_loss_sum
        val_extras["val/shifted_target_count"] = global_tokens
        val_extras["val/lm_loss"] = global_lm_loss
        val_extras["val/perplexity"] = math.exp(global_lm_loss)
        val_extras["val/aux_loss"] = global_aux_loss
        val_extras["val/tokens_evaluated"] = global_tokens
        val_extras["val/num_batches"] = float(n_batches)
        val_extras["val/wall_time_sec"] = time.perf_counter() - val_loop_start
        if pooled_routing_variance:
            for layer_idx, value in pooled_routing_variance.items():
                val_extras[
                    f"val/routing_var_global_per_layer/layer_{layer_idx:02d}"
                ] = value
            val_extras["val/routing_var_global/mean"] = sum(
                pooled_routing_variance.values()
            ) / len(pooled_routing_variance)
        state_hash_after = _formal_v3_validation_state_hash(model_parts)
        val_extras["val/state_hash_before"] = state_hash_before
        val_extras["val/state_hash_after"] = state_hash_after
        if state_hash_before != state_hash_after:
            raise RuntimeError(
                "frozen validation changed checkpoint-visible model state: "
                f"before={state_hash_before} after={state_hash_after}"
            )

        # Log under the same step as the final train log so the W&B point lines
        # up with end-of-training. We pass global_avg_loss=val_lm_loss for
        # convenience — torchtitan's metric logger requires it; the val/* keys
        # are the canonical source.
        # Validation-only restore has no training loop to populate Torchtitan's
        # data-loading timer before this first log call.
        if hasattr(metric_logger, "data_loading_times") and not metric_logger.data_loading_times:
            metric_logger.data_loading_times.append(0.0)
        metric_logger.log(
            train_state.step,
            global_lm_loss,
            global_lm_loss,
            extra_metrics=val_extras,
        )

        if rank0:
            logger.info(
                f"[val] DONE: lm_loss={global_lm_loss:.4f} aux_loss={global_aux_loss:.4f} "
                f"tokens={global_tokens:,.0f} batches={n_batches} "
                f"({val_extras['val/wall_time_sec']:.1f}s)"
            )
            if "val/maxvio" in val_extras:
                logger.info(
                    f"[val] maxvio={val_extras['val/maxvio']:.4f}"
                )
            if "val/routing_var_global/mean" in val_extras:
                logger.info(
                    f"[val] routing_var_global/mean="
                    f"{val_extras['val/routing_var_global/mean']:.6f}"
                )
            if "val/pes/mean" in val_extras:
                logger.info(f"[val] pes/mean={val_extras['val/pes/mean']:.4f}")
    finally:
        for part, was_training in zip(model_parts, original_training_modes):
            part.train(was_training)


# Enable debug tracing on failure: https://pytorch.org/docs/stable/elastic/errors.html
@record
def main(job_config: JobConfig):
    # Register SIGUSR1 handler for checkpoint triggering
    signal.signal(signal.SIGUSR1, _sigusr1_handler)

    logger.info(f"Starting job: {job_config.job.description}")

    if job_config.experimental.custom_model_path:
        utils.import_module_from_path(job_config.experimental.custom_model_path)

    # used for colorful printing
    color = utils.NoColor if job_config.metrics.disable_color_printing else utils.Color

    if job_config.job.print_args:
        logger.info(
            f"{color.green}{json.dumps(job_config.to_dict(), indent=2, sort_keys=True)}{color.reset}"
        )

    # take control of garbage collection to avoid stragglers
    gc_handler = utils.GarbageCollection(gc_freq=job_config.training.gc_freq)

    device_module, device_type = utils.device_module, utils.device_type
    device = torch.device(f"{device_type}:{int(os.environ['LOCAL_RANK'])}")
    # Device has to be set before creating TorchFT manager.
    device_module.set_device(device)
    ft_manager = init_ft_manager(job_config)

    # init distributed
    world_size = int(os.environ["WORLD_SIZE"])
    if not ft_manager.enabled:
        parallel_dims = ParallelDims(
            dp_shard=job_config.training.data_parallel_shard_degree,
            dp_replicate=job_config.training.data_parallel_replicate_degree,
            cp=job_config.experimental.context_parallel_degree,
            tp=job_config.training.tensor_parallel_degree,
            pp=job_config.experimental.pipeline_parallel_degree,
            world_size=world_size,
            enable_loss_parallel=not job_config.training.disable_loss_parallel,
        )
    else:
        parallel_dims = FTParallelDims(
            dp_shard=job_config.training.data_parallel_shard_degree,
            dp_replicate=job_config.training.data_parallel_replicate_degree,
            cp=job_config.experimental.context_parallel_degree,
            tp=job_config.training.tensor_parallel_degree,
            pp=job_config.experimental.pipeline_parallel_degree,
            world_size=world_size,
            enable_loss_parallel=not job_config.training.disable_loss_parallel,
            ft_manager=ft_manager,
        )
    dist_utils.init_distributed(job_config)
    # initialize device memory monitor and get peak flops for MFU calculation
    device_memory_monitor = build_device_memory_monitor()
    gpu_peak_flops = _get_peak_flops_no_fallback(device_memory_monitor.device_name)
    logger.info(f"Peak FLOPS used for computing MFU: {gpu_peak_flops:.3e}")

    # build meshes
    world_mesh = parallel_dims.build_mesh(device_type=device_type)
    if parallel_dims.dp_enabled:
        dp_mesh = world_mesh["dp"]
        dp_degree, dp_rank = dp_mesh.size(), dp_mesh.get_local_rank()
    else:
        dp_degree, dp_rank = 1, 0

    if parallel_dims.pp_enabled:
        raise NotImplementedError(
            "Pipeline parallelism is not supported in this version"
        )
        """
        ! TODO[flame]: We need to fix the pipeline parallelism for flame
        [x] Match the key of models' components with the actual naming
        [ ] Fix the post-init and tie-embedding for pipeline parallelism, HF's transformer automatically
            forces to tie if head is None, we need to handle this case
        [ ]
        """
        pp_mesh = world_mesh["pp"]

    # Set random seed, and maybe enable deterministic mode (mainly for debugging, expect perf loss)
    dist_utils.set_determinism(
        world_mesh, device, job_config.training.seed, job_config.training.deterministic
    )
    train_spec = get_train_spec(job_config.model.name)

    logger.info("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        job_config.model.tokenizer_path,
        trust_remote_code=True,
        model_max_length=int(1e10),
    )
    logger.info(f"{tokenizer}")
    logger.info(
        f"Loading dataset {job_config.training.dataset}"
        f":{job_config.training.dataset_name}"
        if job_config.training.dataset_name is not None
        else ""
    )
    # build_dataset forwards data_files directly to HF load_dataset, which
    # expects a list/str (not comma-separated). When the dataset string itself
    # is a single dataset (no comma), split data_files on comma so the user
    # can pass a convenient "f1,f2,f3" string from the shell. The multi-
    # dataset branch (data.py:629+) already does its own comma-split.
    _train_data_files = job_config.training.data_files
    if (
        isinstance(_train_data_files, str)
        and len(job_config.training.dataset.split(",")) == 1
        and "," in _train_data_files
    ):
        _train_data_files = [s.strip() for s in _train_data_files.split(",") if s.strip()]

    if getattr(job_config.training, "canonical_global_token_stream", False):
        logger.info("Building canonical global token dataloader...")
        if not job_config.validation.data_files:
            raise RuntimeError(
                "canonical_global_token_stream requires validation.data_files "
                "for disjoint no-repeat workflow validation"
            )
        validate_canonical_train_validation_files(
            job_config.training.dataset,
            _train_data_files,
            job_config.validation.data_files,
        )
        dataloader = build_canonical_global_dataloader(
            dataset_root=job_config.training.dataset,
            tokenizer=tokenizer,
            rank=dp_rank,
            world_size=dp_degree,
            batch_size=job_config.training.batch_size,
            seq_len=job_config.training.seq_len,
            context_len=job_config.training.context_len,
            data_files=_train_data_files,
            tokenizer_path=job_config.model.tokenizer_path,
            seed=job_config.training.seed,
            num_workers=job_config.training.num_workers,
            prefetch_factor=job_config.training.prefetch_factor,
            pin_memory=job_config.training.pin_memory,
            persistent_workers=job_config.training.persistent_workers,
            snapshot_every_n_steps=job_config.checkpoint.interval,
            runtime_shuffle=job_config.training.canonical_global_token_stream_shuffle,
        )
    else:
        dataset = build_dataset(
            dataset=job_config.training.dataset,
            dataset_name=job_config.training.dataset_name,
            dataset_split=job_config.training.dataset_split,
            data_dir=job_config.training.data_dir,
            data_files=_train_data_files,
            data_probs=job_config.training.data_probs,
            streaming=job_config.training.streaming,
            shuffle_buffer_size=job_config.training.shuffle_buffer_size,
            parquet_prefetch_limit=job_config.training.parquet_prefetch_limit,
            parquet_range_size_mb=job_config.training.parquet_range_size_mb,
            dp_degree=dp_degree,
            num_workers=job_config.training.num_workers,
            seed=job_config.training.seed,
        )

        logger.info("Building dataloader...")
        dataloader = build_dataloader(
            dataset=dataset,
            tokenizer=tokenizer,
            rank=dp_rank,
            world_size=dp_degree,
            batch_size=job_config.training.batch_size,
            seq_len=job_config.training.seq_len,
            context_len=job_config.training.context_len,
            varlen=job_config.training.varlen,
            num_workers=job_config.training.num_workers,
            pin_memory=job_config.training.pin_memory,
            persistent_workers=job_config.training.persistent_workers,
            snapshot_every_n_steps=job_config.checkpoint.interval,
        )

    logger.info(f"Loading model config from {job_config.model.config}")
    model_config = AutoConfig.from_pretrained(job_config.model.config)
    # set the model configs from training inputs:
    # 1. norm type to decide which norm layer to use
    # 2. disable fused norm if TP is enabled
    # 3. vocab size from tokenizer
    # 4. context_len base on inputs
    if parallel_dims.tp_enabled:
        if model_config.fuse_norm:
            logger.warning(
                f"{color.red}"
                f"Fused norm is not compatible with tensor parallelism. "
                f"Disabling it for now."
                f"{color.reset}"
            )
            model_config.fuse_norm = False
    if parallel_dims.loss_parallel_enabled:
        if model_config.fuse_linear_cross_entropy:
            logger.warning(
                f"{color.red}"
                f"Loss parallel enabled. Disabling fused cross entropy for now."
                f"{color.reset}"
            )
            model_config.fuse_linear_cross_entropy = False
    model_config.vocab_size = max(tokenizer.vocab_size, model_config.vocab_size)

    _exploration_lambda_env = os.environ.get("EXPLORATION_LAMBDA")
    if _exploration_lambda_env is not None and getattr(model_config, "aux_loss_type", "switch") == "loss_free_exploration":
        model_config.exploration_lambda = float(_exploration_lambda_env)
        logger.info(f"Overriding exploration_lambda from env: {model_config.exploration_lambda}")

    _i002_stats_path_env = os.environ.get("I002_GEO_ROUTER_STATS_PATH")
    if _i002_stats_path_env is not None and _i002_stats_path_env.strip():
        if not hasattr(model_config, "geo_router_stats_path"):
            raise ValueError("I002_GEO_ROUTER_STATS_PATH requires a model config with geo_router_stats_path.")
        model_config.geo_router_stats_path = _i002_stats_path_env
        if hasattr(model_config, "geo_router_require_layer_mean_stats"):
            model_config.geo_router_require_layer_mean_stats = True
        logger.info(
            "Overriding model_config.geo_router_stats_path from "
            "I002_GEO_ROUTER_STATS_PATH for fixed R1/R2 mean loading: "
            f"{model_config.geo_router_stats_path}"
        )

    # Anchor-token count env override (ROUTER_HEALTH_ANCHOR_TOKENS): wins over
    # the argparse default, mirroring the env-driven router-health switches
    # (config_manager may be served from a shadow venv that doesn't expose the
    # --metrics.router_health_anchor_tokens flag). Applied BEFORE the model-config
    # sync below so the disagreement buffer and the anchor build agree. Used by
    # both the disagreement probe and the PES validation-anchor probe.
    _anchor_tokens_env = os.environ.get("ROUTER_HEALTH_ANCHOR_TOKENS")
    if _anchor_tokens_env is not None and _anchor_tokens_env.strip():
        try:
            job_config.metrics.router_health_anchor_tokens = int(_anchor_tokens_env)
        except ValueError:
            logger.warning(
                f"[metrics_probe] Ignoring non-int ROUTER_HEALTH_ANCHOR_TOKENS="
                f"{_anchor_tokens_env!r}"
            )

    # Propagate the routing-disagreement anchor-token count from job_config
    # to the model config BEFORE model instantiation so each MoE block can
    # register ``_disagreement_prev_topk`` with the correct shape at
    # ``__init__`` time. Matches how ``rv_sum_scores`` / ``expert_bias`` are
    # sized from model-config knobs.
    _rh_anchor_tokens = int(getattr(job_config.metrics, "router_health_anchor_tokens", 0) or 0)
    if _rh_anchor_tokens > 0 and hasattr(model_config, "router_health_anchor_tokens"):
        if int(model_config.router_health_anchor_tokens) != _rh_anchor_tokens:
            logger.info(
                f"Overriding model_config.router_health_anchor_tokens "
                f"({model_config.router_health_anchor_tokens} -> {_rh_anchor_tokens}) "
                f"from job_config.metrics.router_health_anchor_tokens"
            )
            model_config.router_health_anchor_tokens = _rh_anchor_tokens

    logger.info(
        f"Building model from the config\n{color.green}{model_config}{color.reset}"
    )
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(model_config)
        if (
            getattr(model_config, "fuse_linear_cross_entropy", False)
            and FusedLinearCrossEntropyLoss is not None
        ):
            model.criterion = FusedLinearCrossEntropyLoss(
                num_chunks=8 // parallel_dims.tp
            )
        # defer weight initialization until after parallelisms are applied
        model.apply(lambda m: setattr(m, "_is_hf_initialized", False))
    logger.info(f"{color.blue}\n{model}{color.reset}\n")

    # Build the collection of model converters. No-op if `model.converters` empty
    model_converters = build_model_converters(job_config, parallel_dims)
    model_converters.convert(model)

    # calculate model size and flops per token
    model_param_count, num_flops_per_token = get_nparams_and_flops(
        model, model_config, job_config.training.context_len
    )

    # move sharded model to CPU/GPU and initialize weights via DTensor
    if job_config.checkpoint.create_seed_checkpoint:
        init_device = "cpu"
    elif job_config.training.enable_cpu_offload:
        init_device = "cpu"
    else:
        init_device = device_type

    # apply parallelisms and initialization
    if parallel_dims.pp_enabled:
        # apply PT-D Pipeline Parallel
        (
            pp_schedule,
            model_parts,
            has_first_stage,
            has_last_stage,
        ) = train_spec.pipelining_fn(
            model,
            pp_mesh,
            parallel_dims,
            job_config,
            device,
            model_config,
            train_spec.loss_fn,
        )
        # when PP is enabled, `model` obj is no longer used after this point, model_parts is used instead
        del model

        # For PP with looped schedules, each item in model_parts is one stage-model-chunk.
        # We need to iterate through model_parts to apply SPMD parallelisms, compilation,
        # optimizer, and checkpointing
        for m in model_parts:
            # apply SPMD-style PT-D techniques
            train_spec.parallelize_fn(m, world_mesh, parallel_dims, job_config)
            m.to_empty(device=init_device)
            with torch.no_grad():
                m.post_init()
            m.train()

        # confirm that user will be able to view loss metrics on the console
        ensure_pp_loss_visible(parallel_dims, job_config, color)
    else:
        # apply PT-D Tensor Parallel, activation checkpointing, torch.compile, Data Parallel
        train_spec.parallelize_fn(model, world_mesh, parallel_dims, job_config)
        model.to_empty(device=init_device)
        with torch.no_grad():
            model.post_init()
        model.train()

        model_parts = [model]

    device_mem_stats = device_memory_monitor.get_peak_stats()
    logger.info(
        f"{device_type.upper()} memory usage for model: "
        f"{device_mem_stats.max_reserved_gib:.2f}GiB"
        f"({device_mem_stats.max_reserved_pct:.2f}%)"
    )

    # build optimizer after applying parallelisms to the model
    optimizers = train_spec.build_optimizers_fn(model_parts, job_config, ft_manager)

    # ------------------------------------------------------------------
    # Decoupled-optimizer setup
    # ------------------------------------------------------------------
    # When --optimizer.decouple_aux is enabled, the trainer runs two backward
    # passes per micro-batch (LM-side and aux-side), accumulating into per-param
    # ``grad_lm`` and ``grad_aux`` buffers. The DecoupledOptimizersContainer
    # then applies its two sub-optimizers from the same pre-step weights and
    # combines the resulting deltas with ``aux_loss_coef`` at update time.
    #
    # ``build_optimizers`` already gates this against aux types whose aux loss
    # is logging-only (loss_free / loss_free_exploration), so by this point
    # ``isinstance(optimizers, DecoupledOptimizersContainer)`` implies a
    # genuinely additive aux loss is being optimized.
    decouple_aux_enabled = isinstance(optimizers, DecoupledOptimizersContainer)

    if decouple_aux_enabled:
        # Allocate persistent grad buffers:
        #   - grad_lm: on every trainable parameter (LM update is full-model).
        #   - grad_aux: ONLY on router params (the aux update is restricted
        #     to router weights, matching the physical interpretation of the
        #     auxiliary loss; this avoids paying ~99% of the buffer + state
        #     cost on non-router params).
        #
        # We also cache, per model part, a small set of router-param ids and
        # the matching grad_aux tensor list so the per-micro-batch grad copy
        # can be a tight Python loop over O(#routers) entries rather than
        # O(#all params).
        _decouple_router_id_set_per_model = optimizers._router_param_id_set_per_model
        for m in model_parts:
            for p in m.parameters():
                if not p.requires_grad:
                    continue
                if getattr(p, GRAD_LM_ATTR, None) is None:
                    setattr(p, GRAD_LM_ATTR, torch.zeros_like(p, memory_format=torch.preserve_format))
        for router_params in optimizers._router_params_per_model:
            for p in router_params:
                if getattr(p, GRAD_AUX_ATTR, None) is None:
                    setattr(p, GRAD_AUX_ATTR, torch.zeros_like(p, memory_format=torch.preserve_format))
        # Flat list of all aux-tracked params, in step-order, used both by
        # the per-micro-batch copy loop and by the grad clipper.
        _decouple_all_router_params: list[torch.nn.Parameter] = (
            optimizers.all_aux_params()
        )
        n_router = len(_decouple_all_router_params)
        n_total = sum(
            sum(1 for p in m.parameters() if p.requires_grad)
            for m in model_parts
        )
        logger.info(
            "[optimizer] Decoupled-aux step path ENABLED: 2 backward passes "
            "per micro-batch (LM, aux). aux update is RESTRICTED to %d router "
            "params (%.2f%% of %d trainable params), so grad_aux buffers / aux "
            "optimizer state / aux grad clip all scale with router-param "
            "count, not full model.",
            n_router,
            (100.0 * n_router / max(1, n_total)),
            n_total,
        )
    else:
        _decouple_router_id_set_per_model = None
        _decouple_all_router_params = []

    # Handle absolute lr_min: convert to relative ratio if specified
    if job_config.lr_scheduler.lr_min_absolute is not None:
        base_lr = job_config.optimizer.lr
        lr_min_absolute = job_config.lr_scheduler.lr_min_absolute
        if lr_min_absolute >= base_lr:
            logger.warning(
                f"lr_min_absolute ({lr_min_absolute}) >= optimizer.lr ({base_lr}). "
                f"Setting lr_min to 1.0 (no decay)."
            )
            job_config.lr_scheduler.lr_min = 1.0
        else:
            lr_min_ratio = lr_min_absolute / base_lr
            logger.info(
                f"Using absolute lr_min: {lr_min_absolute:.2e} "
                f"(relative ratio: {lr_min_ratio:.6f} with base_lr={base_lr:.2e})"
            )
            job_config.lr_scheduler.lr_min = lr_min_ratio

    # ------------------------------------------------------------------
    # LR-scheduler total/decay-ratio overrides for two-phase warm-start
    # (see scripts/steplaw/launch_auxloss_optimizer_ablation.sh
    # ``*_adamw_then_pion_phase2_comparable``).
    #
    # Decouples the LR scheduler's notion of "total steps" from the
    # train loop's job_config.training.steps so phase 2 can:
    #   - keep training.steps at the GLOBAL total (so train_state.step
    #     advances 50855..63568 and W&B/checkpoints stay continuous), and
    #   - build a fresh LR schedule whose internal counter (1..phase2_steps)
    #     places the 200-step Pion warmup at phase-2's start and lands the
    #     decay phase at the same global step it would in a 1-phase run.
    #
    # LR_TOTAL_STEPS_OVERRIDE   integer; used as the LR scheduler's total
    #                            (passed via job_config.training.steps for
    #                            the build_lr_schedulers call only).
    # LR_DECAY_RATIO_OVERRIDE   float; sets job_config.lr_scheduler.decay_ratio.
    # ------------------------------------------------------------------
    _lr_total_override_raw = os.environ.get("LR_TOTAL_STEPS_OVERRIDE", "").strip()
    _lr_decay_ratio_override_raw = os.environ.get("LR_DECAY_RATIO_OVERRIDE", "").strip()
    _lr_total_override = int(_lr_total_override_raw) if _lr_total_override_raw else 0
    _orig_training_steps = job_config.training.steps
    _orig_decay_ratio = job_config.lr_scheduler.decay_ratio
    if _lr_total_override > 0:
        logger.info(
            f"[LR override] LR_TOTAL_STEPS_OVERRIDE={_lr_total_override} "
            f"(LR scheduler total; training.steps stays {_orig_training_steps})"
        )
        job_config.training.steps = _lr_total_override
    if _lr_decay_ratio_override_raw:
        _new_decay_ratio = float(_lr_decay_ratio_override_raw)
        logger.info(
            f"[LR override] LR_DECAY_RATIO_OVERRIDE={_new_decay_ratio} "
            f"(was {_orig_decay_ratio})"
        )
        job_config.lr_scheduler.decay_ratio = _new_decay_ratio

    lr_schedulers = train_spec.build_lr_schedulers_fn(optimizers, job_config)

    if _lr_total_override > 0:
        job_config.training.steps = _orig_training_steps
    if _lr_decay_ratio_override_raw:
        job_config.lr_scheduler.decay_ratio = _orig_decay_ratio
    # Post optimizer step model converters hook.
    # e.g. calculate float8 dynamic amax/scale for all-parameter for FSDP2
    # where it issues a single all-reduce for all parameters at once for better performance
    optimizers.register_step_post_hook(
        lambda *args, **kwargs: model_converters.post_optimizer_hook(model_parts)
    )

    train_state = TrainState()

    # load initial checkpoint
    checkpoint = CheckpointManager(
        dataloader=dataloader,
        model_parts=model_parts,
        optimizers=optimizers,
        lr_schedulers=lr_schedulers,
        states={"train_state": train_state},
        job_config=job_config,
        ft_manager=ft_manager,
    )

    checkpoint_lifecycle_enabled = (
        os.environ.get("FORMAL_V3_EXECUTION_MODE", "").strip() == "formal"
        and os.environ.get("FORMAL_V3_VALIDATION_ONLY", "0").strip() != "1"
    )
    if job_config.checkpoint.create_seed_checkpoint:
        assert world_size == 1, (
            "Must create seed checkpoint using a single device, to disable sharding"
        )
        assert job_config.checkpoint.enable_checkpoint, (
            "Must enable checkpointing when creating a seed checkpoint"
        )
        checkpoint.save(curr_step=0, force=True)
        logger.info("Created seed checkpoint")
        return

    checkpoint.load(step=job_config.checkpoint.load_step)
    if not job_config.validation.only:
        validate_checkpoint_resume_lr_state(
            job_config,
            train_state,
            optimizers,
            lr_schedulers,
            logger=logger,
        )

    # Hyperball warm-start radius re-capture. By default r_target is captured
    # at build_optimizers time, which for a warm-start run is BEFORE the
    # phase-1 checkpoint has been loaded — so it would lock the projection
    # radius to the freshly-initialized weights. When --checkpoint.initial_load_path
    # is set, recapture r_target from the just-loaded weights so the post-step
    # projection constrains each weight to ||p_phase1_final||_F.
    if job_config.checkpoint.initial_load_path:
        _hb_records = getattr(optimizers, "_hyperball_records", None)
        if _hb_records:
            from custom_components.hyperball import recapture_r_target
            recapture_r_target(_hb_records)
            if torch.distributed.get_rank() == 0:
                logger.info(
                    "[Hyperball] Re-captured r_target from loaded checkpoint "
                    "for %d constrained params (warm-start radius = ||p_loaded||_F)",
                    len(_hb_records),
                )

    # Pre-phase-2 singular-value normalization (one-shot, after warm-start load).
    # Only triggers when --checkpoint.initial_load_path was set AND the method
    # is not "none". Safe no-op otherwise.
    _sv_method = getattr(job_config.checkpoint, "initial_load_sv_normalize", "none")
    if _sv_method != "none" and job_config.checkpoint.initial_load_path:
        from custom_components.sv_normalize import apply_pre_phase2_sv_normalize
        apply_pre_phase2_sv_normalize(
            model_parts,
            method=_sv_method,
            radius_mode=job_config.checkpoint.initial_load_sv_norm_radius_mode,
            radius_scaler=job_config.checkpoint.initial_load_sv_norm_radius_scaler,
            random_seed=getattr(
                job_config.checkpoint, "initial_load_sv_norm_random_seed", 0
            ),
        )

    _prepare_formal_v3_wandb_contract(job_config)
    metric_logger = build_metrics_processor(job_config, parallel_dims)
    _require_formal_v3_wandb_logger(metric_logger, job_config, parallel_dims)
    # Set dependent attributes for metric_logger
    metric_logger.num_flops_per_token = num_flops_per_token
    metric_logger.optimizers = optimizers  # Pass optimizers if needed by logger logic
    metric_logger.lr_schedulers = (
        lr_schedulers  # Pass schedulers if needed by logger logic
    )

    # Validation-only mode: skip training entirely. Runs run_validation on the
    # just-loaded checkpoint and exits. Useful for evaluating any finished
    # training run after the fact (e.g. when --validation.enabled was off
    # during training). Implies --validation.enabled.
    if job_config.validation.only:
        if torch.distributed.get_rank() == 0:
            logger.info(
                f"{color.red}***** Validation-only mode *****{color.reset}"
            )
            logger.info(
                f"{color.green}  Loaded checkpoint at step {train_state.step:,} "
                f"(load_step={job_config.checkpoint.load_step})"
            )
        if not job_config.validation.data_files:
            raise ValueError(
                "--validation.only requires --validation.data_files to be set."
            )
        try:
            run_validation(
                job_config=job_config,
                model_parts=model_parts,
                tokenizer=tokenizer,
                parallel_dims=parallel_dims,
                world_mesh=world_mesh,
                dp_degree=dp_degree,
                dp_rank=dp_rank,
                device=device,
                device_type=device_type,
                metric_logger=metric_logger,
                train_state=train_state,
            )
        except Exception as exc:
            logger.error(f"[val-only] validation pass failed: {exc!r}", exc_info=True)
            raise
        if torch.distributed.get_rank() == 0:
            logger.info("Sleeping 2 seconds for other ranks to complete")
            time.sleep(2)
        metric_logger.close()
        logger.info("Validation-only run completed")
        return

    retain_paper_training_metrics(metric_logger)

    # plot losses loaded from checkpoint (if any) to TensorBoard
    # NOTE: Loss info after the last log step before checkpoint saving will not be ploted.
    #       This can be avoided by setting checkpoint.interval to be a multiple of metrics.log_freq
    if train_state.step > 0 and len(metric_logger.data_loading_times) > 0:
        for idx, step in enumerate(train_state.log_steps):
            metric_logger.log(
                step,
                global_avg_loss=train_state.global_avg_losses[idx],
                global_max_loss=train_state.global_max_losses[idx],
            )

    data_iterator = iter(dataloader)

    # ------------------------------------------------------------------
    # Streaming-mode resume: fast-forward the freshly-built data iterator
    # so phase-2 (or any warm-start) doesn't re-read tokens phase 1 already
    # consumed. Needs --training.replay_streaming_dataloader AND a
    # checkpoint that restored train_state.step (e.g. via
    # --checkpoint.no_initial_load_model_weights_only +
    # --checkpoint.exclude_from_loading optimizer,lr_scheduler,dataloader).
    # ------------------------------------------------------------------
    if (
        train_state.step > 0
        and getattr(job_config.training, "streaming", False)
        and getattr(job_config.training, "replay_streaming_dataloader", False)
    ):
        skip_batches = (
            train_state.step * job_config.training.gradient_accumulation_steps
        )
        logger.info(
            f"{color.yellow}  Streaming resume: fast-forwarding "
            f"{skip_batches:,} batches ({train_state.step:,} steps "
            f"× {job_config.training.gradient_accumulation_steps} accum) "
            f"to catch up with checkpoint.{color.reset}"
        )
        ff_start = time.perf_counter()
        log_every = 1000
        for i in range(skip_batches):
            try:
                next(data_iterator)
            except StopIteration:
                logger.warning(
                    f"{color.yellow}  Streaming fast-forward: iterator "
                    f"exhausted after {i:,} batches (wanted {skip_batches:,}).{color.reset}"
                )
                break
            if dp_rank == 0 and (i + 1) % log_every == 0:
                elapsed = time.perf_counter() - ff_start
                rate = (i + 1) / max(elapsed, 1e-9)
                eta = (skip_batches - (i + 1)) / max(rate, 1e-9)
                logger.info(
                    f"{color.yellow}    fast-forward: {i + 1:,}/{skip_batches:,} "
                    f"({rate:.1f} batch/s, ETA {eta:.0f}s){color.reset}"
                )
        logger.info(
            f"{color.yellow}  Fast-forward done in "
            f"{time.perf_counter() - ff_start:.1f}s.{color.reset}"
        )
    elif (
        train_state.step > 0
        and getattr(job_config.training, "streaming", False)
    ):
        # If the launcher arranged the warm-start with a disjoint data split,
        # it sets --checkpoint.exclude_from_loading dataloader AND
        # --checkpoint.initial_load_path. In that case the fresh streaming
        # iterator is opening a DIFFERENT TRAIN_DATA_FILES list than phase 1,
        # so "expect token overlap" is wrong. Demote to INFO with accurate
        # wording. Warn only when there's genuine ambiguity (no initial-load
        # path, or dataloader was NOT excluded -> phase 2 was supposed to
        # restore phase-1's data position and silently failed to).
        _exclude = getattr(job_config.checkpoint, "exclude_from_loading", []) or []
        _initial_load_path = getattr(job_config.checkpoint, "initial_load_path", None)
        _dataloader_intentionally_fresh = (
            "dataloader" in _exclude and bool(_initial_load_path)
        )
        if _dataloader_intentionally_fresh:
            logger.info(
                f"{color.yellow}  Streaming dataloader started fresh at step "
                f"{train_state.step:,}. --checkpoint.exclude_from_loading "
                f"contains 'dataloader' with an --checkpoint.initial_load_path "
                f"set, so the launcher arranged a disjoint TRAIN_DATA_FILES "
                f"list for this warm-start (no overlap expected).{color.reset}"
            )
        else:
            logger.warning(
                f"{color.yellow}  Streaming resume detected (step "
                f"{train_state.step:,}) but --training.replay_streaming_dataloader "
                f"is OFF. The fresh iterator will not replay phase-1's data "
                f"position; expect token overlap with the original run.{color.reset}"
            )

    train_context = dist_utils.get_train_context(
        parallel_dims.loss_parallel_enabled,
        job_config.experimental.enable_compiled_autograd,
    )
    maybe_enable_amp = dist_utils.maybe_enable_amp(
        parallel_dims,
        job_config.training.mixed_precision_param,
        device_type,
    )

    # ------------------------------------------------------------------
    # Router-health (BSR + Routing Disagreement) setup.
    # ------------------------------------------------------------------
    # The disagreement probe needs a fixed anchor batch that all DP ranks
    # agree on. Preferred source: --validation.data_files (held-out tokens
    # the model never trains on). Fallback: peek the first training batch
    # and put it back via itertools.chain so the train loop still consumes
    # it on its first iteration.
    # ---- Router-health gating ---------------------------------------------
    # Two independent switches, both source-of-truth = environment variable
    # (argparse is unreliable here because flame/config_manager.py may be
    # served from a shared venv site-packages (e.g. cluster-2:
    # <external-nfs-root>/flame/.venv/.../site-packages/flame/; cluster-1 was
    # <external-data-root>/flame/.venv/...) which does not know about our
    # --metrics.router_health* flags).
    #
    #   ROUTER_HEALTH=1              (default)  enable BSR (cheap, passive
    #                                read-out from the train-step forward).
    #   ROUTER_HEALTH=0                         disable both BSR and the
    #                                disagreement probe.
    #   ROUTER_HEALTH_DISAGREEMENT=1 (default)  enable the disagreement probe
    #                                (one extra no-grad forward over the fixed
    #                                anchor batch per logging interval; the same
    #                                anchor PES uses). Legacy alias
    #                                ROUTER_HEALTH_PERSISTENCE is still honored
    #                                (the probe now reports Temporal
    #                                Disagreement = 1 - top-k overlap).
    #   ROUTER_HEALTH_DISAGREEMENT=0            disable the disagreement probe
    #                                (requires ROUTER_HEALTH=1 to be on at all).
    #                                State lives
    #                                in non-persistent registered buffers on
    #                                each MoE block
    #                                (``_disagreement_prev_topk`` /
    #                                ``_disagreement_has_prev``): FSDP-managed
    #                                like ``ema_load`` but excluded from
    #                                the DCP-saved checkpoint, so resume
    #                                across the buffer-registration change
    #                                stays compatible (the probe right after
    #                                resume just skips the first compare).
    #
    # The argparse-derived ``job_config.metrics.router_health*`` values are
    # honored ONLY as an upgrade path: if our config_manager.py is the one
    # that wins on sys.path AND the user explicitly set the flag to True,
    # we treat that as equivalent to setting the env var. We never use the
    # argparse value to DISABLE a switch the env var enabled (so a stale
    # default in the shadow JobConfig can't silently turn things off).
    def _env_bool(name: str, default: bool) -> bool:
        raw = os.environ.get(name)
        if raw is None:
            return default
        return raw.strip().lower() not in ("0", "false", "no", "off", "")

    _router_health_env = _env_bool("ROUTER_HEALTH", True)
    _router_health_cfg = bool(getattr(job_config.metrics, "router_health", False))
    _router_health_master = _router_health_env or _router_health_cfg

    _router_health_is_moe = (
        len(model_parts) > 0
        and getattr(getattr(model_parts[0], "config", None), "model_type", None)
        == "moe_transformer"
    )
    router_health_enabled = _router_health_master and _router_health_is_moe

    # Disagreement probe switch. ENABLED BY DEFAULT (it shares PES's fixed
    # anchor batch, so the extra cost is one no-grad probe forward per log
    # step). Primary env var is ROUTER_HEALTH_DISAGREEMENT; the legacy
    # ROUTER_HEALTH_PERSISTENCE name is still honored as an alias so existing
    # launch commands keep working (the probe now reports Temporal Disagreement
    # instead of top-1 persistence). Precedence: an explicit ROUTER_HEALTH_-
    # DISAGREEMENT wins; else an explicit (legacy) ROUTER_HEALTH_PERSISTENCE;
    # else default ON. Resolving it this way (rather than OR-ing both with a
    # False default) means a user who disables via EITHER var -- including the
    # legacy name -- actually turns the probe off.
    def _env_tristate(name: str) -> bool | None:
        raw = os.environ.get(name)
        if raw is None:
            return None
        return raw.strip().lower() not in ("0", "false", "no", "off", "")

    _dis_env = _env_tristate("ROUTER_HEALTH_DISAGREEMENT")
    _per_env = _env_tristate("ROUTER_HEALTH_PERSISTENCE")
    if _dis_env is not None:
        _router_health_disagreement_env = _dis_env
    elif _per_env is not None:
        _router_health_disagreement_env = _per_env
    else:
        _router_health_disagreement_env = True
    # argparse cfg only ever UPGRADES (never disables) the env decision, same as
    # the master switch; cfg defaults False both via argparse and via the
    # getattr fallback for a shadow-venv config_manager, so the env default-on
    # above is what makes the probe default-enabled and a env=0 disables it.
    _router_health_disagreement_cfg = bool(
        getattr(job_config.metrics, "router_health_disagreement", False)
        or getattr(job_config.metrics, "router_health_persistence", False)
    )
    router_health_disagreement_enabled = (
        router_health_enabled
        and (_router_health_disagreement_env or _router_health_disagreement_cfg)
    )

    logger.info(
        f"[router_health] BSR={router_health_enabled} "
        f"(env={_router_health_env}, cfg={_router_health_cfg}, "
        f"is_moe={_router_health_is_moe}) "
        f"disagreement={router_health_disagreement_enabled} "
        f"(env={_router_health_disagreement_env}, "
        f"cfg={_router_health_disagreement_cfg})"
    )

    # PES / centroidal-convergence on the FIXED validation-anchor batch (rather
    # than subsampling each live training micro-batch). Opt-in via
    # --metrics.pes_on_validation_anchor, and only when a held-out validation
    # split is configured -- otherwise PES stays on the live per-batch path (the
    # no-val fallback). Reuses the disagreement probe's anchor batch + no-grad
    # probe forward (one combined forward computes disagreement + PES +
    # centroidal + val override_rate). Anchor size is shared with disagreement
    # (--metrics.router_health_anchor_tokens; default 256) and IS the token
    # sample size for PES / centroidal / val_override (they run over the whole
    # anchor batch).
    # env (PES_ON_VALIDATION_ANCHOR) OR argparse cfg, same belt-and-suspenders
    # as the router-health switches (env survives a shadow-venv config_manager
    # that doesn't expose --metrics.pes_on_validation_anchor).
    _pes_anchor_env = _env_bool("PES_ON_VALIDATION_ANCHOR", False)
    _pes_anchor_cfg = bool(getattr(job_config.metrics, "pes_on_validation_anchor", False))
    pes_anchor_enabled = (
        (_pes_anchor_env or _pes_anchor_cfg)
        and bool(job_config.metrics.enable_pes)
        and bool(job_config.validation.data_files)
        and _router_health_is_moe
    )
    logger.info(
        f"[metrics_probe] pes_on_validation_anchor={pes_anchor_enabled} "
        f"(env={_pes_anchor_env}, cfg={_pes_anchor_cfg}, "
        f"enable_pes={bool(job_config.metrics.enable_pes)}, "
        f"val_files={bool(job_config.validation.data_files)}, "
        f"is_moe={_router_health_is_moe})"
    )

    router_health_anchor_batch: dict | None = None
    if router_health_disagreement_enabled or pes_anchor_enabled:
        _fallback_batch = None
        if not job_config.validation.data_files:
            # Need a fallback: peek one batch from the train iterator and
            # re-inject it so step 1 still sees it.
            import itertools as _itertools
            try:
                _peeked = next(data_iterator)
                _fallback_batch = {
                    "input_ids": _peeked["input_ids"].detach().clone().cpu(),
                    "labels": _peeked["labels"].detach().clone().cpu(),
                }
                data_iterator = _itertools.chain([_peeked], data_iterator)
            except StopIteration:
                logger.warning(
                    "[router_health] Train dataloader is empty -- cannot "
                    "build fallback anchor batch."
                )
                _fallback_batch = None
        try:
            router_health_anchor_batch = _build_router_health_anchor_batch(
                job_config=job_config,
                tokenizer=tokenizer,
                dp_degree=dp_degree,
                dp_rank=dp_rank,
                device=device,
                device_type=device_type,
                fallback_batch=_fallback_batch,
            )
        except Exception as exc:
            logger.warning(
                f"[router_health] Anchor batch construction failed: {exc!r}. "
                f"Disagreement probe will be disabled (BSR still works)."
            )
            router_health_anchor_batch = None
        if router_health_anchor_batch is None:
            logger.warning(
                "[router_health] No anchor batch available; routing-disagreement "
                "probe is disabled. (BSR is unaffected.)"
            )

    # variables used to keep info for metrics logging
    device_memory_monitor.reset_peak_stats()

    global_batch_size = (
        job_config.training.batch_size
        * dp_degree
        * job_config.training.gradient_accumulation_steps
    )
    num_tokens_per_step = global_batch_size * job_config.training.seq_len
    # train loop
    logger.info(f"{color.red}***** Running training *****{color.reset}")
    logger.info(f"{color.green}  Training starts at step {train_state.step + 1}")
    logger.info(
        f"{color.green}  Number of tokens per sequence = {job_config.training.seq_len:,}"
    )
    logger.info(
        f"{color.green}  Gradient Accumulation steps = {job_config.training.gradient_accumulation_steps}"
    )
    logger.info(
        f"{color.green}  Instantaneous batch size (per device) = {job_config.training.batch_size:,}"
    )
    logger.info(
        f"{color.green}  Global batch size (w. parallel, distributed & accumulation) = {global_batch_size:,}"
        f" ({num_tokens_per_step:,} tokens)"
    )
    logger.info(
        f"{color.green}  Total optimization steps = {job_config.training.steps:,} "
        f"({job_config.training.steps * num_tokens_per_step:,} tokens)"
    )
    logger.info(
        f"{color.green}  Warmup steps = {job_config.lr_scheduler.warmup_steps:,}"
        f" ({job_config.lr_scheduler.warmup_steps * num_tokens_per_step:,} tokens)"
    )
    logger.info(
        f"{color.green}  Number of parameters = {model_param_count:,} {color.reset}"
    )

    # Precompute WSD schedule parameters used by the
    # `lyapunov_rms_norm_wsd` expert-bias rule. Mirrors torchtitan's
    # build_lr_schedulers: stable_steps fills the gap between warmup and decay,
    # decay_steps defaults to (total_steps - warmup_steps) if decay_ratio is None.
    _wsd_total_steps = int(job_config.training.steps)
    _wsd_warmup_steps = int(job_config.lr_scheduler.warmup_steps)
    if _wsd_warmup_steps > _wsd_total_steps:
        _wsd_warmup_steps = _wsd_total_steps
    _wsd_decay_steps, checkpoint_milestone_steps = (
        resolve_wsd_decay_steps_and_checkpoint_milestones(
            _wsd_total_steps,
            _wsd_warmup_steps,
            job_config.lr_scheduler.decay_ratio,
            checkpoint_decay_step_offset=getattr(model_config, "checkpoint_decay_step_offset", 0),
        )
    )
    _wsd_stable_steps = _wsd_total_steps - _wsd_warmup_steps - _wsd_decay_steps
    # The resolved schedule is used directly without a Formal-only fatal gate.
    _wsd_decay_type = job_config.lr_scheduler.decay_type
    _wsd_min_lr_factor = float(getattr(job_config.lr_scheduler, "lr_min", 0.0) or 0.0)
    _wsd_peak_lr = float(job_config.optimizer.lr)
    _model0_cfg = getattr(model_parts[0], "config", None) if len(model_parts) > 0 else None
    _aux_loss_type_cfg = getattr(_model0_cfg, "aux_loss_type", "switch")
    _loss_free_type_cfg = getattr(_model0_cfg, "loss_free_type", None)
    _bias_update_wsd_active = (
        _aux_loss_type_cfg in ("loss_free", "loss_free_exploration")
        and _loss_free_type_cfg in (
            "lyapunov_rms_norm_wsd",
            "lyapunov_post_rms_norm_wsd",
        )
    )
    if _bias_update_wsd_active:
        logger.info(
            f"{color.green}  Loss-Free bias WSD schedule: warmup={_wsd_warmup_steps} "
            f"stable={_wsd_stable_steps} decay={_wsd_decay_steps} "
            f"decay_type={_wsd_decay_type} min_lr_factor={_wsd_min_lr_factor} "
            f"peak_lr={_wsd_peak_lr}{color.reset}"
        )

    # Optional early stop (env-driven, read directly here to stay robust to a
    # shadow-venv config_manager — same convention as ROUTER_HEALTH/EXPLORATION
    # _LAMBDA). When > 0, training halts AFTER this step while leaving
    # job_config.training.steps (and therefore the entire LR schedule) at the
    # full value, so the first EARLY_STOP_STEPS steps are bit-identical to the
    # corresponding prefix of the full-length production run.
    _early_stop_steps = int(os.environ.get("EARLY_STOP_STEPS", "0") or "0")
    if _early_stop_steps > 0:
        logger.info(
            f"{color.yellow}  EARLY_STOP_STEPS={_early_stop_steps}: training "
            f"will halt after step {_early_stop_steps} (LR schedule still built "
            f"for the full {job_config.training.steps:,} steps).{color.reset}"
        )

    if (
        getattr(_model0_cfg, "moe_hybrid_v3_router", False)
        and any(
            hasattr(m, "hybrid_v3_bootstrap_required")
            and m.hybrid_v3_bootstrap_required()
            for m in model_parts
        )
    ):
        def _bootstrap_first_hybrid_v3_batch(batch):
            input_ids = batch["input_ids"].to(device_type)
            cu_seqlens = (
                batch["cu_seqlens"].to(device_type)
                if "cu_seqlens" in batch
                else None
            )
            if cu_seqlens is not None:
                position_ids = prepare_position_ids(cu_seqlens).to(torch.int32)
            else:
                position_ids = (
                    torch.arange(0, input_ids.shape[1], device=device_type)
                    .repeat(input_ids.shape[0], 1)
                    .to(torch.int32)
                )
            optional_context_parallel_ctx = (
                dist_utils.create_context_parallel_ctx(
                    cp_mesh=world_mesh["cp"],
                    cp_buffers=[input_ids, position_ids],
                    cp_seq_dims=[1, 1],
                    cp_no_restore_buffers={input_ids, position_ids},
                    cp_rotate_method=job_config.experimental.context_parallel_rotate_method,
                )
                if parallel_dims.cp_enabled
                else None
            )
            with torch.no_grad(), train_context(optional_context_parallel_ctx), maybe_enable_amp:
                model(
                    input_ids=input_ids,
                    position_ids=position_ids,
                    cu_seqlens=cu_seqlens,
                    hybrid_v3_bootstrap=True,
                )
            for model_part in model_parts:
                model_part.bootstrap_hybrid_v3_routers()

        data_iterator = _replay_first_batch_after_hybrid_v3_bootstrap(data_iterator, _bootstrap_first_hybrid_v3_batch)
        logger.info("Completed I008 first-real-batch bootstrap; replaying the same batch at step 1")

    with (
        maybe_enable_profiling(
            job_config, global_step=train_state.step
        ) as torch_profiler,
        maybe_enable_memory_snapshot(
            job_config, global_step=train_state.step
        ) as memory_profiler,
    ):
        while train_state.step < job_config.training.steps:
            train_state.step += 1
            gc_handler.run(train_state.step)
            should_log_metrics = metric_logger.should_log(train_state.step)
            enable_pes_metrics = (
                should_log_metrics
                and job_config.metrics.enable_pes
                # When PES is computed on the fixed validation anchor, the live
                # per-batch PES probe is turned off so PES is sourced solely from
                # the held-out anchor probe forward below.
                and not pes_anchor_enabled
                and len(model_parts) > 0
                and getattr(getattr(model_parts[0], "config", None), "model_type", None)
                == "moe_transformer"
            )
            enable_rv_metrics = (
                should_log_metrics
                and bool(job_config.metrics.enable_routing_variance)
                and len(model_parts) > 0
                and getattr(getattr(model_parts[0], "config", None), "model_type", None)
                == "moe_transformer"
            )
            enable_load_balance_metrics = (
                should_log_metrics
                and job_config.metrics.enable_load_balance
                and len(model_parts) > 0
                and getattr(getattr(model_parts[0], "config", None), "model_type", None)
                == "moe_transformer"
            )
            _aux_loss_type = getattr(
                getattr(model_parts[0], "config", None), "aux_loss_type", "switch"
            ) if len(model_parts) > 0 else "switch"

            aux_loss_coef_t = None
            aux_loss_decay = False
            if (
                len(model_parts) > 0
                and getattr(getattr(model_parts[0], "config", None), "model_type", None)
                == "moe_transformer"
                and _aux_loss_type not in ("loss_free", "loss_free_exploration")
            ):
                base_aux_loss_coef = float(
                    getattr(model_parts[0].config, "aux_loss_coef", 0.0)
                )
                aux_loss_decay = getattr(model_parts[0].config, "aux_loss_decay", False)
                if aux_loss_decay:
                    aux_loss_coef_t = base_aux_loss_coef / (max(train_state.step, 1) ** 0.5)
                else:
                    aux_loss_coef_t = base_aux_loss_coef

            optimizers.zero_grad()
            if decouple_aux_enabled:
                # Also zero the persistent grad_lm/grad_aux buffers; the standard
                # zero_grad() above only touches p.grad.
                optimizers.zero_decoupled_grads()

            losses = []
            aux_losses = []  # Track auxiliary losses for MoE models
            orth_losses = []  # Track SimBal orthogonality losses
            custom_metric_accumulators = {}
            # do gradient accumulation if enabled
            for _accum_idx in range(job_config.training.gradient_accumulation_steps):
                # get batch
                data_load_start = time.perf_counter()
                batch = next(data_iterator)
                input_ids, labels = batch["input_ids"], batch["labels"]

                # Update metrics processor state before forward/backward
                metric_logger.ntokens_since_last_log += labels.numel()
                train_state.token += (
                    labels.numel()
                    * parallel_dims.world_size
                    // parallel_dims.non_data_parallel_size
                )
                metric_logger.data_loading_times.append(
                    time.perf_counter() - data_load_start
                )

                input_ids = input_ids.to(device_type)

                """
                TODO[flame]: We need to carefully handle the position_ids for TP/CP
                Depending on the Models'PE, the position_ids might be different.

                e.g. for TP
                    For RoPE, all ranks have the same position_ids. [FOR HF model]
                    For sinusoidal, each rank has the coresponding chunked  position_ids. [FOR HF model]

                e.g. for CP, [optional_context_parallel_ctx shoudl automatically distbute the position_ids]
                    Each rank has the coresponding chunked position_ids. [FOR All model]

                """
                labels = labels.to(device_type)
                cu_seqlens = (
                    batch["cu_seqlens"].to(device_type)
                    if "cu_seqlens" in batch
                    else None
                )
                if cu_seqlens is not None:
                    position_ids = prepare_position_ids(cu_seqlens).to(torch.int32)
                else:
                    position_ids = (
                        torch.arange(0, input_ids.shape[1], device=device_type)
                        .repeat(input_ids.shape[0], 1)
                        .to(torch.int32)
                    )
                # apply context parallelism if cp is enabled
                # ensure CP handles the separate freqs_cis buffer for each pp stage
                optional_context_parallel_ctx = (
                    dist_utils.create_context_parallel_ctx(
                        cp_mesh=world_mesh["cp"],
                        cp_buffers=[input_ids, labels, position_ids],
                        cp_seq_dims=[1, 1, 1],
                        cp_no_restore_buffers={input_ids, labels, position_ids},
                        cp_rotate_method=job_config.experimental.context_parallel_rotate_method,
                    )
                    if parallel_dims.cp_enabled
                    else None
                )

                # #! TODO[flame], we should distribute the position_ids as well with CP
                if parallel_dims.pp_enabled:
                    raise NotImplementedError(
                        "Pipeline parallelism is not supported in this version"
                    )
                    # Pipeline Parallel forward / backward inside step() call
                    with train_context(optional_context_parallel_ctx):
                        targets, losses = (
                            (labels, []) if has_last_stage else (None, None)
                        )

                        if has_first_stage:
                            pp_schedule.step(input_ids, target=targets, losses=losses)
                        else:
                            pp_schedule.step(target=targets, losses=losses)

                    # accumulate losses across pipeline microbatches
                    # TODO: PP+FSDP unexpectedly puts the loss back to the CPU
                    loss = (
                        torch.mean(torch.stack(losses)).to(device)
                        if has_last_stage
                        else torch.tensor([-1.0], device=device)
                    )
                else:
                    # Non-PP forward / backward
                    with train_context(optional_context_parallel_ctx):
                        with maybe_enable_amp:
                            model_kwargs = dict(
                                input_ids=input_ids,
                                labels=labels,
                                position_ids=position_ids,
                                cu_seqlens=cu_seqlens,
                            )
                            _needs_training_iter = (
                                (aux_loss_coef_t is not None and aux_loss_decay)
                                or _aux_loss_type == "loss_free_exploration"
                            )
                            if _needs_training_iter:
                                model_kwargs["training_iteration"] = train_state.step
                            if enable_pes_metrics:
                                model_kwargs["collect_pes_metrics"] = True
                                model_kwargs["pes_token_sample_size"] = job_config.metrics.pes_token_sample_size
                            if enable_rv_metrics:
                                model_kwargs["collect_rv_metrics"] = True
                            if enable_load_balance_metrics:
                                model_kwargs["collect_load_balance_metrics"] = True
                            if router_health_enabled:
                                # Cheap per-micro-batch BSR (loss-free only).
                                model_kwargs["collect_router_health"] = True
                            routing_variance_snapshot = (
                                _snapshot_routing_variance_state(model_parts)
                                if enable_rv_metrics
                                else []
                            )
                            output = model(**model_kwargs)
                            if routing_variance_snapshot:
                                _globalize_routing_variance_state(
                                    model_parts,
                                    routing_variance_snapshot,
                                    (
                                        world_mesh["dp_cp"].get_group()
                                        if (
                                            parallel_dims.dp_replicate_enabled
                                            or parallel_dims.dp_shard_enabled
                                            or parallel_dims.cp_enabled
                                        )
                                        else None
                                    ),
                                )
                        loss = (
                            output.loss
                            / job_config.training.gradient_accumulation_steps
                        )
                        if decouple_aux_enabled:
                            # Two-backward path: backward LM-side objective and
                            # raw aux objective separately, accumulating into
                            # per-param ``grad_lm`` / ``grad_aux`` buffers.
                            #
                            # We backward the *raw* aux loss (no aux_loss_coef)
                            # so optimizer state tracks the unscaled aux gradient
                            # direction; the coefficient is applied later when
                            # combining the two parameter updates inside
                            # DecoupledOptimizersContainer.decoupled_step.
                            lm_loss_t = (
                                output.lm_loss
                                / job_config.training.gradient_accumulation_steps
                            )
                            aux_loss_t_raw = getattr(output, "aux_loss", None)
                            aux_loss_t_for_bwd = (
                                aux_loss_t_raw
                                / job_config.training.gradient_accumulation_steps
                            ) if aux_loss_t_raw is not None else None

                            # ORDER MATTERS: run the aux pass FIRST with
                            # retain_graph=True, then the LM pass with the
                            # default (retain_graph=False). Doing it in this
                            # order means the LM backward frees the full
                            # forward-activation graph as it goes, so peak
                            # memory between forward and the next forward
                            # stays bounded by 1x forward activations (same
                            # as the standard, coupled path).
                            #
                            # If we did LM first with retain_graph=True, the
                            # subsequent aux pass (using torch.autograd.grad
                            # on a router-only subgraph) would only release
                            # saved tensors on its tiny subgraph and would
                            # NEVER free the rest of the LM graph -- causing
                            # activations to accumulate across micro-batches
                            # and OOM during the next micro-batch's forward.
                            if aux_loss_t_for_bwd is not None:
                                # Aux pass: use ``torch.autograd.grad`` with
                                # explicit ``inputs=router_params`` so autograd
                                # PRUNES the backward subgraph to the path
                                # router_params -> aux_loss. This skips the
                                # full down-the-tower backward (and its FSDP
                                # reduce-scatters / activation traversal) that
                                # a plain ``.backward()`` would incur on every
                                # non-router parameter, even though we'd
                                # ultimately drop those grads.
                                #
                                # ``allow_unused=True`` so that any router
                                # param not on the aux subgraph (e.g. a
                                # dense-layer router) is tolerated; its grad
                                # will be None and grad_aux is left unchanged.
                                aux_grads = torch.autograd.grad(
                                    aux_loss_t_for_bwd,
                                    _decouple_all_router_params,
                                    retain_graph=True,
                                    allow_unused=True,
                                )
                                for _p, _g in zip(
                                    _decouple_all_router_params, aux_grads,
                                ):
                                    if _g is not None:
                                        getattr(_p, GRAD_AUX_ATTR).add_(_g)
                                # Drop our reference to the aux grads so the
                                # underlying tensors can be freed by the LM
                                # backward as their saved-tensor refcounts go
                                # to zero.
                                del aux_grads

                            # LM backward over the full model. retain_graph
                            # defaults to False here, so all forward-saved
                            # tensors get released as the backward unwinds.
                            lm_loss_t.backward()
                            for _m in model_parts:
                                for _p in _m.parameters():
                                    if _p.grad is not None:
                                        getattr(_p, GRAD_LM_ATTR).add_(_p.grad)
                                        _p.grad = None
                            # Drop the autograd graph held by ``output.loss``
                            # (we never backward through it; it's combined
                            # only for logging the displayed metric).
                            loss = loss.detach()
                        else:
                            loss.backward()

                        # Extract aux_loss if available (for MoE models)
                        aux_loss = getattr(output, 'aux_loss', None)
                        if aux_loss is not None:
                            aux_losses.append(aux_loss.detach() / job_config.training.gradient_accumulation_steps)
                        orth_loss = getattr(output, 'orth_loss', None)
                        if orth_loss is not None:
                            orth_losses.append(orth_loss.detach() / job_config.training.gradient_accumulation_steps)
                        if router_health_enabled or enable_pes_metrics or enable_rv_metrics or getattr(_model0_cfg, "moe_geometric_router", False) or _aux_loss_type in ("switch", "loss_free", "loss_free_exploration", "expert_div", "lyapunov_lb", "lyapunov_var", "lyapunov_ce"):
                            for m in model_parts:
                                if hasattr(m, "get_custom_metrics"):
                                    current_custom_metrics = m.get_custom_metrics()
                                    for key, value in current_custom_metrics.items():
                                        scalar_value = (
                                            value.detach().float().item()
                                            if isinstance(value, torch.Tensor)
                                            else float(value)
                                        )
                                        custom_metric_accumulators.setdefault(key, []).append(scalar_value)
                                    break

                losses.append(loss)
            if getattr(_model0_cfg, "moe_hybrid_v3_router", False):
                for m in model_parts:
                    if hasattr(m, "update_hybrid_v3_centroids_after_microbatch"):
                        with torch.no_grad():
                            m.update_hybrid_v3_centroids_after_microbatch()
            loss = sum(losses)

            # clip gradients
            if decouple_aux_enabled:
                # Clip each grad buffer (lm, aux) independently using the same
                # max_norm. The trainer's clip helper operates on ``p.grad``,
                # so we swap the buffer in/out of ``p.grad`` around each call.
                # The aux clip operates ONLY on router params (the only ones
                # with a grad_aux buffer), keeping cost proportional to router
                # count rather than full model.
                _trainable_all = [
                    p for m in model_parts for p in m.parameters() if p.requires_grad
                ]
                # ---- LM-side clip (full model) ----
                for p in _trainable_all:
                    p.grad = getattr(p, GRAD_LM_ATTR)
                grad_norm = dist_utils.clip_grad_norm_(
                    _trainable_all,
                    job_config.training.max_norm,
                    foreach=True,
                    pp_mesh=pp_mesh if parallel_dims.pp_enabled else None,
                )
                # The clip writes back into p.grad, which IS p.grad_lm (same
                # tensor reference), so no copy needed.
                for p in _trainable_all:
                    p.grad = None
                # ---- Aux-side clip (router params only) ----
                if _decouple_all_router_params:
                    for p in _decouple_all_router_params:
                        p.grad = getattr(p, GRAD_AUX_ATTR)
                    grad_norm_aux = dist_utils.clip_grad_norm_(
                        _decouple_all_router_params,
                        job_config.training.max_norm,
                        foreach=True,
                        pp_mesh=pp_mesh if parallel_dims.pp_enabled else None,
                    )
                    for p in _decouple_all_router_params:
                        p.grad = None
                else:
                    grad_norm_aux = torch.tensor(0.0, device=device)
            else:
                grad_norm = dist_utils.clip_grad_norm_(
                    [p for m in model_parts for p in m.parameters()],
                    job_config.training.max_norm,
                    foreach=True,
                    pp_mesh=pp_mesh if parallel_dims.pp_enabled else None,
                )
                grad_norm_aux = None
            # optimizer step
            checkpoint.maybe_wait_for_staging()
            _norm_invalid = grad_norm.isnan() or grad_norm.isinf()
            if grad_norm_aux is not None:
                _norm_invalid = _norm_invalid or grad_norm_aux.isnan() or grad_norm_aux.isinf()
            optimizer_step_applied = False
            if job_config.training.skip_nan_inf and _norm_invalid:
                logger.warning(
                    f"Skipping optimizer step - detected invalid gradient norm: lm={grad_norm:.4f}"
                    + (f" aux={grad_norm_aux:.4f}" if grad_norm_aux is not None else "")
                )
                if decouple_aux_enabled:
                    optimizers.zero_decoupled_grads()
                else:
                    optimizers.zero_grad()
                train_state.skipped_step += 1
            else:
                # NOTE: router_decomp (the delta_W = W_t - W_{t-1} spectral
                # decomposition) is disabled, so the per-step W_{t-1} snapshot
                # that fed it is no longer taken (it would otherwise run every
                # step, including FSDP full_tensor() collectives per MoE layer).
                # Re-enable ``snapshot_router_weights()`` here if router_decomp
                # is ever turned back on.
                if getattr(_model0_cfg, "moe_hybrid_v1_router", False):
                    for m in model_parts:
                        if hasattr(m, "snapshot_hybrid_v1_router_state"):
                            with torch.no_grad():
                                m.snapshot_hybrid_v1_router_state()
                if getattr(_model0_cfg, "moe_hybrid_v3_router", False):
                    for m in model_parts:
                        if hasattr(m, "snapshot_hybrid_v3_router_state"):
                            with torch.no_grad():
                                m.snapshot_hybrid_v3_router_state()
                if decouple_aux_enabled:
                    # aux_loss_coef_t is set above for non-loss-free MoE; for the
                    # decouple path it is guaranteed non-None (we disable decouple
                    # for loss-free upstream).
                    _coef_for_step = (
                        float(aux_loss_coef_t) if aux_loss_coef_t is not None else 0.0
                    )
                    optimizers.decoupled_step(_coef_for_step)
                    optimizer_step_applied = True
                    optimizers.zero_decoupled_grads()
                else:
                    optimizers.step()
                    optimizer_step_applied = True

            # TODO (alex): make it a after training step hook
            if (
                optimizer_step_applied
                and hasattr(model.config, 'bias_update_speed')
                and model.config.bias_update_speed > 0
            ):
                for m in model_parts:
                    with torch.no_grad():
                        m.update_expert_bias()
            # Loss-Free expert bias update for moe_transformer (sonicmoe).
            # Both "loss_free" and "loss_free_exploration" need bias updates;
            # the per-block forward already gates whether the bias actually
            # influences routing (only loss-free blocks register expert_bias).
            _bias_kwargs = {}
            if _aux_loss_type in ("loss_free", "loss_free_exploration") and _bias_update_wsd_active:
                _bias_kwargs = dict(
                    step=train_state.step,
                    peak_lr=_wsd_peak_lr,
                    warmup_steps=_wsd_warmup_steps,
                    stable_steps=_wsd_stable_steps,
                    decay_steps=_wsd_decay_steps,
                    decay_type=_wsd_decay_type,
                    min_lr_factor=_wsd_min_lr_factor,
                )
            update_loss_free_biases_after_optimizer_step(
                model_parts,
                aux_loss_type=_aux_loss_type,
                optimizer_step_applied=optimizer_step_applied,
                bias_kwargs=_bias_kwargs,
            )
            if getattr(_model0_cfg, "moe_hybrid_v3_router", False):
                for m in model_parts:
                    if hasattr(m, "finish_hybrid_v3_optimizer_interval"):
                        with torch.no_grad():
                            m.finish_hybrid_v3_optimizer_interval(
                                optimizer_step_applied=optimizer_step_applied
                            )
            # Geometric Power-Router side-state: solve the QB balancing bias and
            # step the Lloyd/barycenter centroids from this optimizer step's
            # DP-all-reduced statistics. Mutually exclusive with the loss-free
            # path above (different MoE-architecture toggle).
            if getattr(_model0_cfg, "moe_geometric_router", False):
                for m in model_parts:
                    if hasattr(m, "update_geometric_routers"):
                        with torch.no_grad():
                            m.update_geometric_routers(train_state.step)
            if optimizer_step_applied:
                _reset_formal_v1_maxvio_optimizer_batch_state(model_parts)
            # Cosine functional router: retract each router row back onto the
            # unit sphere AFTER the optimizer step (the manifold projection that
            # makes the gradient-trained router geometric-like). No-op unless
            # moe_cosine_router is set. Runs alongside the loss-free expert-bias
            # update above (the cosine router pairs with a loss-free base).
            # GATED OFF when ObliqueMuon is active: ObliqueMuon already takes the
            # tangent-space step AND retracts the rows onto the oblique manifold
            # inside its own optimizer.step(), so this post-step renormalize is
            # redundant (and the oblique math assumes it owns the retraction).
            if (
                getattr(_model0_cfg, "moe_cosine_router", False)
                or getattr(_model0_cfg, "moe_hybrid_v1_router", False)
            ) and not getattr(job_config.optimizer, "enable_oblique", False):
                for m in model_parts:
                    if hasattr(m, "project_cosine_routers"):
                        with torch.no_grad():
                            m.project_cosine_routers()
            if optimizer_step_applied and getattr(_model0_cfg, "moe_hybrid_v1_router", False):
                for m in model_parts:
                    if hasattr(m, "update_hybrid_v1_routers"):
                        with torch.no_grad():
                            m.update_hybrid_v1_routers(train_state.step)
            lr_schedulers.step()

            # log metrics - Use MetricsProcessor
            if should_log_metrics:
                if (
                    parallel_dims.dp_replicate_enabled
                    or parallel_dims.dp_shard_enabled
                    or parallel_dims.cp_enabled
                ):
                    loss = loss.detach()
                    # Use dist_mean/max on the accumulated loss for the step
                    global_avg_loss, global_max_loss = (
                        dist_utils.dist_mean(
                            loss,
                            world_mesh["dp_cp"],
                        ),
                        dist_utils.dist_max(
                            loss,
                            world_mesh["dp_cp"],
                        ),
                    )
                else:
                    # Scale back the loss before logging
                    global_avg_loss = global_max_loss = loss.item()

                # Update train state tokens and elapsed time
                time_now = time.perf_counter()
                time_delta = (
                    time_now - metric_logger.time_last_log
                )  # Use metric_logger's time
                train_state.elapsed += timedelta(seconds=time_delta)
                train_state.log_steps.append(train_state.step)
                train_state.global_avg_losses.append(global_avg_loss)
                train_state.global_max_losses.append(global_max_loss)

                # Log using the metric processor
                last_lr = lr_schedulers.schedulers[0].get_last_lr()[0]
                eta = (
                    train_state.elapsed
                    * (job_config.training.steps - train_state.step)
                    / train_state.step
                )

                # Collect extra metrics
                extra_metrics_dict = {
                    "optimizer/lr": last_lr,
                    "optimizer/grad_norm": grad_norm.item(),
                    "optimizer/skipped_step": train_state.skipped_step,
                }
                if grad_norm_aux is not None:
                    extra_metrics_dict["optimizer/grad_norm_aux"] = grad_norm_aux.item()
                    extra_metrics_dict["optimizer/decouple_aux"] = 1.0

                # Add aux_loss metrics for MoE models (moe_transformer, moe_loop_transformer)
                if len(aux_losses) > 0:
                    # Sum accumulated aux_losses
                    total_aux_loss = sum(aux_losses)
                    if (
                        parallel_dims.dp_replicate_enabled
                        or parallel_dims.dp_shard_enabled
                        or parallel_dims.cp_enabled
                    ):
                        global_avg_aux_loss = dist_utils.dist_mean(
                            total_aux_loss,
                            world_mesh["dp_cp"],
                        )
                    else:
                        global_avg_aux_loss = total_aux_loss.item()

                    avg_aux_loss_scalar = (
                        global_avg_aux_loss.item()
                        if isinstance(global_avg_aux_loss, torch.Tensor)
                        else global_avg_aux_loss
                    )
                    extra_metrics_dict["loss/aux_loss"] = avg_aux_loss_scalar

                    avg_loss_scalar = (
                        global_avg_loss.item()
                        if isinstance(global_avg_loss, torch.Tensor)
                        else global_avg_loss
                    )
                    if _aux_loss_type == "expert_div":
                        extra_metrics_dict["loss/lm_loss"] = avg_loss_scalar - avg_aux_loss_scalar
                        extra_metrics_dict["loss/aux_coef"] = 1.0
                    elif _aux_loss_type in ("loss_free", "loss_free_exploration"):
                        extra_metrics_dict["loss/lm_loss"] = avg_loss_scalar
                        extra_metrics_dict["loss/aux_coef"] = 0.0
                    else:
                        aux_loss_coef = (
                            aux_loss_coef_t
                            if aux_loss_coef_t is not None
                            else getattr(model_parts[0].config, 'aux_loss_coef', 0.01)
                        )
                        extra_metrics_dict["loss/lm_loss"] = avg_loss_scalar - aux_loss_coef * avg_aux_loss_scalar
                        extra_metrics_dict["loss/aux_coef"] = aux_loss_coef

                elif _aux_loss_type in ("loss_free", "loss_free_exploration"):
                    # No output.aux_loss tensor (bias-only balancing); still log under
                    # loss/* so W&B panels match switch / Lyapunov runs.
                    avg_loss_scalar = (
                        global_avg_loss.item()
                        if isinstance(global_avg_loss, torch.Tensor)
                        else global_avg_loss
                    )
                    extra_metrics_dict["loss/lm_loss"] = avg_loss_scalar
                    extra_metrics_dict["loss/aux_coef"] = 0.0
                if len(orth_losses) > 0:
                    total_orth_loss = sum(orth_losses)
                    if (
                        parallel_dims.dp_replicate_enabled
                        or parallel_dims.dp_shard_enabled
                        or parallel_dims.cp_enabled
                    ):
                        global_avg_orth_loss = dist_utils.dist_mean(
                            total_orth_loss,
                            world_mesh["dp_cp"],
                        )
                    else:
                        global_avg_orth_loss = total_orth_loss.item()
                    avg_orth_loss_scalar = (
                        global_avg_orth_loss.item()
                        if isinstance(global_avg_orth_loss, torch.Tensor)
                        else global_avg_orth_loss
                    )
                    extra_metrics_dict["router_health/router_orth_loss"] = (
                        avg_orth_loss_scalar
                    )
                    orth_coef = getattr(
                        getattr(model_parts[0], "config", None), "orth_loss_coef", 0.0
                    )
                    if orth_coef > 0:
                        extra_metrics_dict["loss/orth_loss"] = avg_orth_loss_scalar
                        extra_metrics_dict["loss/orth_coef"] = orth_coef
                        if "loss/lm_loss" in extra_metrics_dict:
                            extra_metrics_dict["loss/lm_loss"] -= (
                                orth_coef * avg_orth_loss_scalar
                            )

                # Add ParScale metrics if available (cosine similarity + aggregation entropy)
                for m in model_parts:
                    if hasattr(m, 'get_parscale_cosine_similarities'):
                        parscale_metrics = m.get_parscale_cosine_similarities()
                        extra_metrics_dict.update(parscale_metrics)
                        break

                # ObliqueMuon dual-convergence diagnostics (tangency residual /
                # per-row multiplier magnitude). No-op unless the optimizer is the
                # ObliqueWithMuonContainer (--optimizer.enable_oblique); computed
                # here, at the log cadence, so the .item() reductions are rare.
                if hasattr(optimizers, "get_oblique_metrics"):
                    _oblique_metrics = optimizers.get_oblique_metrics()
                    if _oblique_metrics:
                        extra_metrics_dict.update(_oblique_metrics)

                if len(custom_metric_accumulators) > 0:
                    aggregated_extras = _aggregate_custom_metrics(
                        custom_metric_accumulators=custom_metric_accumulators,
                        parallel_dims=parallel_dims,
                        world_mesh=world_mesh,
                        device=device,
                        keep_per_layer_router_bias=job_config.metrics.pes_log_per_layer,
                        prefix="",
                    )
                    extra_metrics_dict.update(aggregated_extras)

                # Anchor probe: one extra no-grad forward over the fixed
                # validation-anchor batch, run at the wandb log cadence so its
                # values land at the same step as the surrounding loss / lr
                # metrics. Collects routing disagreement and/or the token-sampling
                # diagnostics (PES + centroidal + held-out val_override_rate)
                # depending on which are enabled -- both ride one forward.
                # Side-effect-free on training state (skipped via is_metrics_probe
                # in the block forward).
                if router_health_anchor_batch is not None and (
                    router_health_disagreement_enabled or pes_anchor_enabled
                ):
                    try:
                        probe_extras = _run_router_health_probe(
                            model_parts=model_parts,
                            anchor_batch=router_health_anchor_batch,
                            parallel_dims=parallel_dims,
                            world_mesh=world_mesh,
                            device=device,
                            device_type=device_type,
                            train_context=train_context,
                            maybe_enable_amp=maybe_enable_amp,
                            collect_disagreement=router_health_disagreement_enabled,
                            collect_pes=pes_anchor_enabled,
                            # None => use ALL anchor tokens. The anchor batch is
                            # already the fixed sample (router_health_anchor_tokens,
                            # default 256), so PES/centroidal run over the whole
                            # set rather than re-subsampling it.
                            pes_token_sample_size=None,
                        )
                        extra_metrics_dict.update(probe_extras)
                    except Exception as exc:
                        logger.warning(
                            f"[metrics_probe] Anchor probe failed at "
                            f"step {train_state.step}: {exc!r}"
                        )

                metric_logger.log(
                    train_state.step,
                    global_avg_loss,
                    global_max_loss,
                    extra_metrics=extra_metrics_dict,
                )

                # Build log message with optional aux_loss info
                log_msg = f"{color.blue}lr: {last_lr:.4e} gnorm: {grad_norm:5.2f}"
                if "loss/lm_loss" in extra_metrics_dict and "loss/aux_loss" in extra_metrics_dict:
                    log_msg += f" {color.green}lm_loss: {extra_metrics_dict['loss/lm_loss']:.4f} aux_loss: {extra_metrics_dict['loss/aux_loss']:.4f}"
                log_msg += f" {color.magenta}[{str(train_state.elapsed).split('.')[0]:>8}<{str(eta).split('.')[0]:>8}]{color.reset}"
                logger.info(log_msg)

            # Check for external save trigger (file or signal)
            force_save = (train_state.step == job_config.training.steps) or _check_save_trigger()
            milestone_save = train_state.step in checkpoint_milestone_steps
            # DIAGNOSTIC: DCP get_optimizer_state_dict raises KeyError when an
            # optimizer param object is no longer in model.named_parameters()
            # (a stale/replaced parameter -- e.g. an FSDP2 reshard_after_forward
            # block left unsharded by a no-backward probe forward; see the
            # reshard in _run_router_health_probe). Before saving, report any
            # such param by name/shape so a regression is caught immediately.
            _ckpt_interval = int(getattr(job_config.checkpoint, "interval", 0) or 0)
            _will_save = force_save or milestone_save or (
                _ckpt_interval > 0 and train_state.step % _ckpt_interval == 0
            )
            if _will_save:
                try:
                    _opts = getattr(optimizers, "optimizers", [optimizers])
                    for _mp, _opt in zip(model_parts, _opts):
                        _id_to_name = {id(p): n for n, p in _mp.named_parameters()}
                        _flat = [
                            (g.get("names", [None] * len(g["params"]))[i]
                             if g.get("names") else None, p)
                            for g in _opt.param_groups
                            for i, p in enumerate(g["params"])
                        ]
                        for _idx, (_nm, _p) in enumerate(_flat):
                            if id(_p) not in _id_to_name:
                                logger.warning(
                                    "[ckpt-diag] step %d: optimizer param idx=%d "
                                    "name=%s shape=%s requires_grad=%s is NOT in "
                                    "model.named_parameters() (stale object).",
                                    train_state.step, _idx, _nm,
                                    tuple(_p.shape), _p.requires_grad,
                                )
                except Exception as _diag_exc:
                    logger.warning("[ckpt-diag] check failed: %r", _diag_exc)
            if _will_save:
                checkpoint.save(train_state.step, force=force_save or milestone_save)
                if checkpoint_lifecycle_enabled:
                    _run_formal_checkpoint_lifecycle(
                        checkpoint_root=Path(checkpoint.folder),
                        saved_step=train_state.step,
                        milestone_steps=checkpoint_milestone_steps,
                        device=device,
                    )

            # signal the profiler that the next profiling step has started
            if torch_profiler:
                torch_profiler.step()
            if memory_profiler:
                memory_profiler.step()

            # reduce timeout after first train step for faster signal
            # (assuming lazy init and compilation are finished)
            if train_state.step == 1:
                dist_utils.set_pg_timeouts(
                    timeout=timedelta(seconds=job_config.comm.train_timeout_seconds),
                    world_mesh=world_mesh,
                )

            # Env-driven early stop: halt once we've fully processed and logged
            # the requested step. Placed at the end of the loop body so step
            # EARLY_STOP_STEPS gets the same forward/backward/optimizer/metrics
            # treatment as in the full run before we break.
            if _early_stop_steps > 0 and train_state.step >= _early_stop_steps:
                logger.info(
                    f"{color.yellow}Reached EARLY_STOP_STEPS={_early_stop_steps} "
                    f"at step {train_state.step}; stopping training (skipping the "
                    f"remaining {job_config.training.steps - train_state.step:,} "
                    f"scheduled steps).{color.reset}"
                )
                break

    # Post-training validation pass (gated by --validation.enabled).
    try:
        run_validation(
            job_config=job_config,
            model_parts=model_parts,
            tokenizer=tokenizer,
            parallel_dims=parallel_dims,
            world_mesh=world_mesh,
            dp_degree=dp_degree,
            dp_rank=dp_rank,
            device=device,
            device_type=device_type,
            metric_logger=metric_logger,
            train_state=train_state,
        )
    except Exception as exc:
        # Don't let a val-pass failure tear down the run after a successful
        # training finish; just log loudly.
        logger.error(f"[val] validation pass failed: {exc!r}", exc_info=True)

    if torch.distributed.get_rank() == 0:
        logger.info("Sleeping 2 seconds for other ranks to complete")
        time.sleep(2)

    metric_logger.close()
    logger.info("Training completed")


if __name__ == "__main__":
    init_logger()
    config = JobConfig()
    config.parse_args()
    main(config)
    torch.distributed.destroy_process_group()
