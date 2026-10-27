"""Frozen-checkpoint collection of the statistics reported in the paper."""

from __future__ import annotations

import importlib
import os
from pathlib import Path
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from typing import Any

import torch
import yaml

from flame.formal_v3_checkpoint_metrics import (
    FrozenValidationMetricAccumulator, merge_rank_artifacts,
    serialize_numeric_artifact, write_json_artifact_atomic,
)
from flame.formal_v3_checkpoint_metric_data import (
    build_checkpoint_metric_dataloader, current_batch_provenance,
)

def load_suite_contract() -> dict[str, Any]:
    """Load the persistent paper-validation configuration."""
    path = Path(os.environ["FORMAL_V3_VALIDATION_SUITE_CONFIG"])
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def input_token_budget_for_shifted_targets(
    shifted_targets: int, *, seq_len: int
) -> int | None:
    if shifted_targets == (2**63 - 1):
        return None
    if shifted_targets <= 0 or seq_len <= 1:
        raise ValueError("validation target and sequence length must be positive")
    sequence_count = (shifted_targets + seq_len - 2) // (seq_len - 1)
    return sequence_count * seq_len


class ValidationOnlyOptimizers:
    def __init__(self) -> None:
        self._post_hooks: list[Any] = []

    def state_dict(self) -> dict[str, Any]:
        return {}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state:
            raise RuntimeError("validation-only optimizer state must remain excluded")

    def register_step_post_hook(self, hook: Any) -> None:
        self._post_hooks.append(hook)


class ValidationOnlySchedulers:
    def state_dict(self) -> dict[str, Any]:
        return {}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state:
            raise RuntimeError("validation-only scheduler state must remain excluded")


def install_validation_only_builders(base: Any, config: Any):
    spec = base.get_train_spec(config.model.name)
    original_optimizer = spec.build_optimizers_fn
    original_scheduler = spec.build_lr_schedulers_fn
    spec.build_optimizers_fn = lambda *_args, **_kwargs: ValidationOnlyOptimizers()
    spec.build_lr_schedulers_fn = lambda *_args, **_kwargs: ValidationOnlySchedulers()

    def restore() -> None:
        spec.build_optimizers_fn = original_optimizer
        spec.build_lr_schedulers_fn = original_scheduler

    return restore


@contextmanager
def validation_dataloader_adapter(base: Any, config: Any):
    """Install only the data boundary used by the selected historical validator."""
    configured_tokens = int(config.validation.tokens)
    original_runtime_tokens = config.validation.tokens
    if configured_tokens != (2**63 - 1):
        shifted_per_sequence = int(config.validation.seq_len) - 1
        world_size = (
            torch.distributed.get_world_size()
            if torch.distributed.is_available() and torch.distributed.is_initialized()
            else 1
        )
        validation_batch_size = int(
            config.validation.batch_size
            if config.validation.batch_size and config.validation.batch_size > 0
            else config.training.batch_size
        )
        shifted_per_global_batch = (
            shifted_per_sequence * validation_batch_size * world_size
        )
        target_tokens_per_rank = max(1, configured_tokens // world_size)
        rank_batch_count = (
            target_tokens_per_rank
            + validation_batch_size * shifted_per_sequence
            - 1
        ) // (validation_batch_size * shifted_per_sequence)
        configured_tokens = rank_batch_count * shifted_per_global_batch
        config.validation.tokens = configured_tokens
    original = base.build_canonical_global_dataloader

    def build_suite_dataloader(**kwargs: Any) -> Any:
        return build_checkpoint_metric_dataloader(
            **kwargs,
            global_input_token_budget=input_token_budget_for_shifted_targets(
                configured_tokens, seq_len=int(kwargs["seq_len"])
            ),
        )

    base.build_canonical_global_dataloader = build_suite_dataloader
    try:
        yield
    finally:
        base.build_canonical_global_dataloader = original
        config.validation.tokens = original_runtime_tokens


def install_read_only_checkpoint_manager(base: Any):
    historical_manager = base.CheckpointManager

    class ReadOnlyCheckpointManager:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            checkpoint = kwargs["job_config"].checkpoint
            historical_keep_latest_k = checkpoint.keep_latest_k
            historical_async_mode = checkpoint.async_mode
            try:
                checkpoint.keep_latest_k = 0
                checkpoint.async_mode = "disabled"
                self._manager = historical_manager(*args, **kwargs)
            finally:
                checkpoint.keep_latest_k = historical_keep_latest_k
                checkpoint.async_mode = historical_async_mode

        def load(self, *args: Any, **kwargs: Any) -> Any:
            return self._manager.load(*args, **kwargs)

        def __getattr__(self, name: str) -> Any:
            return getattr(self._manager, name)

    base.CheckpointManager = ReadOnlyCheckpointManager

    def restore() -> None:
        base.CheckpointManager = historical_manager

    return restore


def _select_trainer(method: str):
    from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

    record = load_suite_contract()["method_contracts"][method]
    base = importlib.import_module(record.get("trainer_module", "flame.train_formal_v3"))
    owner = importlib.import_module(record["route_module"])
    AutoConfig.register(owner.MoETransformerConfig.model_type, owner.MoETransformerConfig, exist_ok=True)
    AutoModel.register(owner.MoETransformerConfig, owner.MoETransformerModel, exist_ok=True)
    AutoModelForCausalLM.register(owner.MoETransformerConfig, owner.MoETransformerForCausalLM, exist_ok=True)
    return getattr(base, "base", base)


def _install_suite_validation(base: Any, config: Any):
    """Collect only paper statistics around the unchanged validation forward."""
    from flame.formal_v3_checkpoint_metrics import observe_dispatch
    from flame.formal_v3_geometric_atlas import (
        finalize_empirical_centers, local_geometry_sample_rows, router_row_geometry,
    )

    original = base.run_validation
    contract = load_suite_contract()
    method = os.environ["FORMAL_V3_CHECKPOINT_METRIC_METHOD"]
    record = contract["method_contracts"][method]
    active_layer: ContextVar[int | None] = ContextVar("paper_metric_layer", default=None)

    @wraps(original)
    def wrapped(**kwargs: Any) -> None:
        parts = kwargs["model_parts"]
        model_config = parts[0].config
        expert_count = int(model_config.num_experts)
        top_k = int(model_config.num_experts_per_tok)
        rank = torch.distributed.get_rank()
        world_size = torch.distributed.get_world_size()
        accumulator = FrozenValidationMetricAccumulator(
            num_experts=expert_count,
        )
        samples: dict[str, Any] = {}
        hooks = []
        layer_tokens: dict[int, list[Any]] = {}
        cached_provenance = None
        flattened: dict[str, Any] = {}

        def consume(observation: Any) -> None:
            nonlocal cached_provenance, flattened
            provenance = current_batch_provenance()
            if provenance is not cached_provenance:
                flattened = {
                    "categories": [str(value) for sequence in provenance["category"] for value in sequence],
                    "documents": [str(value) for sequence in provenance["document_id"] for value in sequence],
                    "sequences": [
                        int(sequence_id)
                        for sequence_id, sequence in zip(provenance["global_sequence_id"], provenance["token_id"])
                        for _ in sequence
                    ],
                }
                cached_provenance = provenance
            routes = torch.as_tensor(observation.expert_indices).reshape(-1, top_k).detach().cpu()
            token_rows = (
                torch.as_tensor(observation.token_indices).reshape(-1, top_k)[:, 0].detach().cpu()
                if observation.token_indices is not None
                else torch.arange(routes.shape[0])
            )
            positions = token_rows.tolist()
            accumulator.update(
                layer=observation.layer, actual_indices=routes,
                categories=[flattened["categories"][index] for index in positions],
                document_ids=[flattened["documents"][index] for index in positions],
                sequence_ids=[flattened["sequences"][index] for index in positions],
            )
            layer = str(observation.layer)
            if rank == 0 and layer not in samples:
                geometry = contract["geometry"]
                source_count = int(geometry["source_sequences"])
                sequences = provenance["token_id"][:source_count]
                actual_ids = provenance["global_sequence_id"][:source_count]
                identities, rows = local_geometry_sample_rows(
                    token_sequences=sequences, sequence_ids=list(range(len(sequences))),
                    sequence_length=int(config.validation.seq_len),
                    sample_tokens=int(geometry["sample_tokens"]),
                    seed=int(geometry["sample_seed"]), source_sequences=source_count,
                )
                identities = [
                    str(actual_ids[int(identity.split(":", 1)[0])]) + ":" + identity.split(":", 1)[1]
                    for identity in identities
                ]
                position_to_route = {position: index for index, position in enumerate(positions)}
                route_rows = torch.tensor([position_to_route[int(row)] for row in rows])
                hidden = torch.as_tensor(observation.router_inputs)
                samples[layer] = {
                    "hidden": hidden.index_select(0, rows.to(hidden.device)).detach().cpu(),
                    "routes": routes.index_select(0, route_rows),
                    "identities": identities,
                    "categories": [flattened["categories"][int(row)] for row in rows],
                }

        def before(module: Any, _args: Any) -> None:
            layer_tokens.setdefault(id(module), []).append(active_layer.set(int(module.layer_idx)))

        def after(module: Any, _args: Any, _output: Any) -> None:
            active_layer.reset(layer_tokens[id(module)].pop())

        class MetricLoggerProxy:
            def __getattr__(self, name: str) -> Any:
                return getattr(kwargs["metric_logger"], name)

            def log(self, *args: Any, **log_kwargs: Any) -> Any:
                local = accumulator.finalize()
                payloads = [None] * world_size if rank == 0 else None
                router_rows = {}
                if record["router_row_selector"] != "NOT_APPLICABLE":
                    for part in parts:
                        for module in part.modules():
                            layer = getattr(module, "layer_idx", None)
                            if hasattr(module, "moe") and str(layer) not in router_rows:
                                value = module.moe.router.weight.detach()
                                materialize = getattr(value, "full_tensor", None)
                                if callable(materialize):
                                    value = materialize()
                                router_rows[str(layer)] = router_row_geometry(value)
                torch.distributed.gather_object(local, payloads, dst=0)
                if rank == 0:
                    merged = merge_rank_artifacts(payloads, window_tokens=contract["window_tokens"])
                    extra = log_kwargs["extra_metrics"]
                    merged["validation_metrics"] = {
                        key: extra[key] for key in (
                            "val/loss_numerator", "val/shifted_target_count",
                            "val/lm_loss", "val/perplexity",
                        )
                    }
                    output = Path(os.environ["METRIC_OUTPUT_ROOT"]) / os.environ["WANDB_NAME"]
                    output.mkdir(parents=True, exist_ok=True)
                    write_json_artifact_atomic(output / "dispatch-global.json", serialize_numeric_artifact(merged))
                    geometry = {"method": method, "num_experts": expert_count, "layers": {}}
                    raw = {}
                    for layer, sample in sorted(samples.items(), key=lambda item: int(item[0])):
                        raw[layer] = sample["hidden"].to(torch.bfloat16)
                        geometry["layers"][layer] = {
                            "sample": {
                                "identities": sample["identities"],
                                "categories": sample["categories"],
                                "actual_top2": sample["routes"].tolist(),
                                "raw_hidden_file_key": layer,
                            },
                            "empirical_centers": finalize_empirical_centers(
                                raw_hidden_rows=sample["hidden"], actual_top2=sample["routes"],
                                expert_count=expert_count,
                            ),
                            "router_rows": router_rows.get(layer, {
                                "status": "NOT_APPLICABLE", "selector_owner": record.get("selector_owner"),
                            }),
                        }
                    torch.save(raw, output / "geometry-samples.pt")
                    write_json_artifact_atomic(output / "geometry-global.json", geometry)
                    display_name = os.environ["WANDB_NAME"]
                    write_json_artifact_atomic(output / f"{display_name}--manifest.json", {
                        "method": method,
                        "display_name": display_name,
                        "group": contract["wandb"]["group"],
                        "seed": None,
                        "validation_seed": int(config.validation.seed),
                        "checkpoint": {"path": str(config.checkpoint.initial_load_path)},
                        "dataset": {"actual_shifted_targets": int(extra["val/shifted_target_count"])},
                        "global_artifact_path": str(output / "dispatch-global.json"),
                    })
                    write_json_artifact_atomic(output / f"{display_name}--geometry-manifest.json", {
                        "artifacts": {"global": str(output / "geometry-global.json")},
                    })
                return kwargs["metric_logger"].log(*args, **log_kwargs)

        for part in parts:
            for module in part.modules():
                if hasattr(module, "moe"):
                    hooks.append(module.register_forward_pre_hook(before))
                    hooks.append(module.register_forward_hook(after))
        dispatch_owner = importlib.import_module(record["dispatch_module"])
        try:
            with validation_dataloader_adapter(base, config), observe_dispatch(
                dispatch_owner, attribute=record["dispatch_attribute"],
                layer_getter=active_layer.get, on_observation=consume,
            ):
                original(**{**kwargs, "metric_logger": MetricLoggerProxy()})
        finally:
            for hook in hooks:
                hook.remove()

    base.run_validation = wrapped

    def restore() -> None:
        base.run_validation = original

    return restore


def main() -> None:
    method = os.environ["FORMAL_V3_CHECKPOINT_METRIC_METHOD"]
    base = _select_trainer(method)
    restorers = []
    try:
        base.init_logger()
        config = base.JobConfig()
        config.parse_args()
        restorers.append(_install_suite_validation(base, config))
        restorers.append(install_validation_only_builders(base, config))
        restorers.append(install_read_only_checkpoint_manager(base))
        base.main(config)
    finally:
        for restore in reversed(restorers):
            restore()
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
