# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import json
import itertools
import math
import os
import random
import signal
import time
from datetime import timedelta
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
from torchtitan.components.metrics import build_device_memory_monitor, build_metrics_processor, ensure_pp_loss_visible
# from torchtitan.components.optimizer import build_optimizers
from torchtitan.distributed import ParallelDims
from torchtitan.distributed import utils as dist_utils
from torchtitan.protocols.model_converter import build_model_converters
from torchtitan.protocols.train_spec import TrainSpec, get_train_spec, register_train_spec
from torchtitan.tools import utils
from torchtitan.tools.logging import init_logger, logger
from torchtitan.tools.profiling import maybe_enable_memory_snapshot, maybe_enable_profiling

from custom_components.optimizer import build_optimizers

from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoTokenizer

import custom_models
from custom_models.moe_transformer.configuration_moe_transformer_formal_v3 import MoETransformerConfig as FormalV3MoETransformerConfig
from custom_models.moe_transformer.modeling_moe_transformer_formal_v3 import (
    MoETransformerForCausalLM as FormalV3MoETransformerForCausalLM,
    MoETransformerModel as FormalV3MoETransformerModel,
)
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
from flame.tools.utils_charlie_moe_gglr_scaling_ablation_v1_k8s import get_nparams_and_flops
from scripts.charlie_moe_gglr_scaling_ablation_v1_checkpoint_k8s import (
    FORMAL_V3_CHECKPOINT_SCHEMA_IDENTITY,
    manage_formal_checkpoint_lifecycle,
)

AutoConfig.register(FormalV3MoETransformerConfig.model_type, FormalV3MoETransformerConfig, exist_ok=True)
AutoModel.register(FormalV3MoETransformerConfig, FormalV3MoETransformerModel, exist_ok=True)
AutoModelForCausalLM.register(FormalV3MoETransformerConfig, FormalV3MoETransformerForCausalLM, exist_ok=True)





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
    aux_loss, and paper load-violation metrics under a "val/" W&B prefix.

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

    total_loss_weighted = 0.0
    total_aux_loss_weighted = 0.0
    total_tokens_local = 0
    layer_expert_counts_local: dict[int, torch.Tensor] = {}
    layer_routed_tokens_local: dict[int, int] = {}
    layer_top_k: dict[int, int] = {}
    model_config = model_parts[0].config
    validation_num_layers = int(model_config.num_hidden_layers)
    validation_num_experts = int(model_config.num_experts)
    validation_top_k = int(model_config.num_experts_per_tok)
    n_batches = 0
    val_iter = iter(val_dataloader)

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

                with train_context(None):
                    with maybe_enable_amp:
                        output = model_parts[0](**model_kwargs)

                n_tokens_batch = _formal_v3_shifted_target_count(labels)
                if n_tokens_batch == 0:
                    continue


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


                # Per-layer custom metrics for this batch.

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


        if not pooled_counts:
            raise RuntimeError("frozen validation collected no routed-expert assignments")

        frozen_metrics = _formal_v3_finalize_validation_metrics(
            loss_sum=global_loss_sum,
            target_count=global_tokens,
            layer_expert_counts=pooled_counts,
            layer_routed_tokens=pooled_routed_tokens,
            layer_top_k=pooled_top_k,
        )
        val_extras = {f"val/{key}": value for key, value in frozen_metrics.items()}
        val_extras["val/loss_numerator"] = global_loss_sum
        val_extras["val/shifted_target_count"] = global_tokens
        val_extras["val/lm_loss"] = global_lm_loss
        val_extras["val/perplexity"] = math.exp(global_lm_loss)
        val_extras["val/aux_loss"] = global_aux_loss
        val_extras["val/tokens_evaluated"] = global_tokens
        val_extras["val/num_batches"] = float(n_batches)
        val_extras["val/wall_time_sec"] = time.perf_counter() - val_loop_start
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

    lr_schedulers = train_spec.build_lr_schedulers_fn(optimizers, job_config)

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

    metric_logger = build_metrics_processor(job_config, parallel_dims)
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
        _deterministic_direct_seek = bool(
            os.environ.get("I002_DETERMINISTIC_RESUME_GLOBAL_SEQUENCE_INDEX")
        ) and bool(os.environ.get("I002_DETERMINISTIC_SEQUENCE_SEEK_INDEX_PATH"))
        if _deterministic_direct_seek:
            logger.info(
                f"{color.yellow}  Streaming dataloader directly positioned at "
                f"the configured deterministic global sequence index for step "
                f"{train_state.step:,}.{color.reset}"
            )
        elif _dataloader_intentionally_fresh:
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

    # Resolve checkpoint milestones from the configured learning-rate schedule.
    _wsd_total_steps = int(job_config.training.steps)
    _wsd_warmup_steps = int(job_config.lr_scheduler.warmup_steps)
    if _wsd_warmup_steps > _wsd_total_steps:
        _wsd_warmup_steps = _wsd_total_steps
    _, checkpoint_milestone_steps = (
        resolve_wsd_decay_steps_and_checkpoint_milestones(
            _wsd_total_steps,
            _wsd_warmup_steps,
            job_config.lr_scheduler.decay_ratio,
        )
    )
    # The resolved schedule is used directly without a Formal-only fatal gate.
    _model0_cfg = getattr(model_parts[0], "config", None) if len(model_parts) > 0 else None

    # Optional observation bound from the persistent run YAML. The bound counts
    # applied optimizer updates, while job_config.training.steps remains the
    # full production budget used by the LR scheduler and checkpoint policy.
    _observation_steps = int(
        getattr(job_config.training, "observation_steps", 0) or 0
    )
    _observation_optimizer_updates = 0
    if _observation_steps > 0:
        logger.info(
            f"{color.yellow}  observation_steps={_observation_steps}: training "
            f"will halt after {_observation_steps} applied optimizer updates "
            f"(LR schedule still built "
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
            _aux_loss_type = getattr(
                getattr(model_parts[0], "config", None), "aux_loss_type", "switch"
            ) if len(model_parts) > 0 else "switch"


            optimizers.zero_grad()

            losses = []
            aux_losses = []  # Track auxiliary losses for MoE models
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
                            output = model(**model_kwargs)
                        loss = (
                            output.loss
                            / job_config.training.gradient_accumulation_steps
                        )
                        loss.backward()

                        # Extract aux_loss if available (for MoE models)
                        aux_loss = getattr(output, 'aux_loss', None)
                        if aux_loss is not None:
                            aux_losses.append(aux_loss.detach() / job_config.training.gradient_accumulation_steps)

                losses.append(loss)
            if getattr(_model0_cfg, "moe_hybrid_v3_router", False):
                for m in model_parts:
                    if hasattr(m, "update_hybrid_v3_centroids_after_microbatch"):
                        with torch.no_grad():
                            m.update_hybrid_v3_centroids_after_microbatch()
            loss = sum(losses)

            # clip gradients
            grad_norm = dist_utils.clip_grad_norm_(
                [p for m in model_parts for p in m.parameters()],
                job_config.training.max_norm,
                foreach=True,
                pp_mesh=pp_mesh if parallel_dims.pp_enabled else None,
            )
            # optimizer step
            checkpoint.maybe_wait_for_staging()
            _norm_invalid = grad_norm.isnan() or grad_norm.isinf()
            optimizer_step_applied = False
            if job_config.training.skip_nan_inf and _norm_invalid:
                logger.warning(
                    f"Skipping optimizer step - detected invalid gradient norm: lm={grad_norm:.4f}"
                )
                optimizers.zero_grad()
                train_state.skipped_step += 1
            else:
                if getattr(_model0_cfg, "moe_hybrid_v3_router", False):
                    for m in model_parts:
                        if hasattr(m, "snapshot_hybrid_v3_router_state"):
                            with torch.no_grad():
                                m.snapshot_hybrid_v3_router_state()
                optimizers.step()
                optimizer_step_applied = True

            if _observation_steps > 0 and optimizer_step_applied:
                _observation_optimizer_updates += 1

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
            update_loss_free_biases_after_optimizer_step(
                model_parts,
                aux_loss_type=_aux_loss_type,
                optimizer_step_applied=optimizer_step_applied,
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
                            m.update_geometric_routers()
            # Cosine functional router: retract each router row back onto the
            # unit sphere AFTER the optimizer step (the manifold projection that
            # makes the gradient-trained router geometric-like). No-op unless
            # moe_cosine_router is set. Runs alongside the loss-free expert-bias
            # update above (the cosine router pairs with a loss-free base).
            # GATED OFF when ObliqueMuon is active: ObliqueMuon already takes the
            # tangent-space step AND retracts the rows onto the oblique manifold
            # inside its own optimizer.step(), so this post-step renormalize is
            # redundant (and the oblique math assumes it owns the retraction).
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
                    if _aux_loss_type in ("loss_free",):
                        extra_metrics_dict["loss/lm_loss"] = avg_loss_scalar
                        extra_metrics_dict["loss/aux_coef"] = 0.0
                    else:
                        aux_loss_coef = getattr(model_parts[0].config, 'aux_loss_coef', 0.01)
                        extra_metrics_dict["loss/lm_loss"] = avg_loss_scalar - aux_loss_coef * avg_aux_loss_scalar
                        extra_metrics_dict["loss/aux_coef"] = aux_loss_coef

                elif _aux_loss_type in ("loss_free",):
                    # No output.aux_loss tensor (bias-only balancing); still log under
                    # loss/* so W&B panels match switch / Lyapunov runs.
                    avg_loss_scalar = (
                        global_avg_loss.item()
                        if isinstance(global_avg_loss, torch.Tensor)
                        else global_avg_loss
                    )
                    extra_metrics_dict["loss/lm_loss"] = avg_loss_scalar
                    extra_metrics_dict["loss/aux_coef"] = 0.0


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
            # Save at the configured interval and required milestones.
            _ckpt_interval = int(getattr(job_config.checkpoint, "interval", 0) or 0)
            _will_save = force_save or milestone_save or (
                _ckpt_interval > 0 and train_state.step % _ckpt_interval == 0
            )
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

            # Persistent observation bound: halt once the requested number of
            # applied optimizer updates has been fully processed and logged.
            # The check remains at the end of the loop body so the final update
            # receives the same optimizer/metrics/checkpoint treatment as a
            # full-length run before we break.
            if (
                _observation_steps > 0
                and _observation_optimizer_updates >= _observation_steps
            ):
                logger.info(
                    f"{color.yellow}Reached observation_steps={_observation_steps} "
                    f"after {_observation_optimizer_updates} applied optimizer "
                    f"updates at global step {train_state.step}; stopping training "
                    f"(skipping the "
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
        logger.error(f"[val] validation pass failed: {exc!r}", exc_info=True)
        raise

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
