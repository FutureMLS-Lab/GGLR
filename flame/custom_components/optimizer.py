# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import logging
from typing import Any, TypeVar

import torch
import torch.nn as nn
from torch.optim import Optimizer

from torchtitan.components.ft import FTManager
from torchtitan.config_manager import JobConfig

from torchtitan.components.optimizer import OptimizersContainer, OptimizersInBackwardContainer, FTOptimizersContainer

from .muon_v2 import Muon, get_default_muon_param_groups

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=Optimizer)


def _get_tied_parameter_name_sets(model_parts: list[nn.Module]) -> list[list[str]]:
    tied_name_sets: list[list[str]] = []
    for model in model_parts:
        by_param_id: dict[int, list[str]] = {}
        try:
            named_parameters = model.named_parameters(remove_duplicate=False)
        except TypeError:  # pragma: no cover - older torch compatibility
            named_parameters = model.named_parameters()
        for name, param in named_parameters:
            if param.requires_grad:
                by_param_id.setdefault(id(param), []).append(name)
        tied_name_sets.extend(names for names in by_param_id.values() if len(names) > 1)
    return tied_name_sets


def _prune_tied_parameter_optimizer_state_aliases(
    state_dict: dict[str, Any],
    tied_name_sets: list[list[str]],
    preferred_name: str,
) -> dict[str, Any]:
    pruned = dict(state_dict)
    for names in tied_name_sets:
        if preferred_name not in names:
            continue
        for root in ("state", "param_groups"):
            preferred_prefix = f"{root}.{preferred_name}."
            if not any(k.startswith(preferred_prefix) for k in pruned):
                continue
            for name in names:
                if name == preferred_name:
                    continue
                prefix = f"{root}.{name}."
                for key in [k for k in pruned if k.startswith(prefix)]:
                    pruned.pop(key)
    return pruned


class TiedParameterAliasOptimizersContainer(OptimizersContainer):
    """Standard optimizer container with tied-parameter restore compatibility."""

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        augmented = _add_tied_parameter_optimizer_state_aliases(
            state_dict, self.model_parts
        )
        try:
            super().load_state_dict(augmented)
            return
        except ValueError as exc:
            if "parameter group" not in str(exc):
                raise
            original_exc = exc
        except KeyError as exc:
            original_exc = exc

        tied_name_sets = _get_tied_parameter_name_sets(self.model_parts)
        preferred_names = []
        for names in tied_name_sets:
            preferred_names.extend(
                sorted(names, key=lambda name: ("lm_head.weight" not in name, name))
            )
        for preferred_name in dict.fromkeys(preferred_names):
            pruned = _prune_tied_parameter_optimizer_state_aliases(
                augmented, tied_name_sets, preferred_name
            )
            if pruned == augmented:
                continue
            try:
                super().load_state_dict(pruned)
                logger.info(
                    "[optimizer] Loaded checkpoint optimizer state with tied "
                    "parameter alias %s as the optimizer FQN.",
                    preferred_name,
                )
                return
            except (KeyError, ValueError):
                continue
        try:
            _load_flat_optimizer_state_by_current_param_order(
                augmented, self.model_parts, self.optimizers
            )
            logger.info(
                "[optimizer] Loaded checkpoint optimizer state by current "
                "parameter order after tied-parameter FQN restore failed."
            )
            return
        except Exception:
            raise original_exc


def _load_flat_optimizer_state_by_current_param_order(
    state_dict: dict[str, Any],
    model_parts: list[nn.Module],
    optimizers: list[Optimizer],
) -> None:
    for model, optimizer in zip(model_parts, optimizers):
        param_names_by_id: dict[int, list[str]] = {}
        try:
            named_parameters = model.named_parameters(remove_duplicate=False)
        except TypeError:  # pragma: no cover - older torch compatibility
            named_parameters = model.named_parameters()
        for name, param in named_parameters:
            param_names_by_id.setdefault(id(param), []).append(name)

        current_sd = optimizer.state_dict()
        params: list[nn.Parameter] = [
            param for group in optimizer.param_groups for param in group["params"]
        ]
        param_names: list[list[str]] = [
            param_names_by_id.get(id(param), []) for param in params
        ]
        suffixes_by_param: list[set[str]] = []
        for idx, names in enumerate(param_names):
            suffixes: set[str] = set()
            for name in names:
                prefix = f"state.{name}."
                suffixes.update(k[len(prefix):] for k in state_dict if k.startswith(prefix))
            suffixes_by_param.append(suffixes)

        loaded_state: dict[int, dict[str, Any]] = {}
        missing_state_names: list[str] = []
        for idx, names in enumerate(param_names):
            suffixes = suffixes_by_param[idx]
            if not suffixes:
                missing_state_names.append(names[0] if names else f"param_index_{idx}")
                continue
            group_idx = next(
                group_idx
                for group_idx, group in enumerate(current_sd["param_groups"])
                if idx in group["params"]
            )
            group = current_sd["param_groups"][group_idx]
            optimizer_name = type(optimizer).__name__
            if (
                group.get("use_muon", False)
                and optimizer_name == "Muon"
            ):
                group_expected_suffixes = {"momentum_buffer"}
            elif (
                group.get("use_muon") is False and optimizer_name == "Muon"
            ):
                group_expected_suffixes = {"step", "moment1", "moment2"}
            elif suffixes & {"exp_avg", "exp_avg_sq"} or optimizer_name == "AdamW":
                group_expected_suffixes = {"step", "exp_avg", "exp_avg_sq"}
            elif "momentum_buffer" in suffixes:
                group_expected_suffixes = {"momentum_buffer"}
            else:
                group_expected_suffixes = set(suffixes)
            missing_suffixes = group_expected_suffixes - suffixes
            if missing_suffixes:
                preview_suffixes = ",".join(sorted(missing_suffixes)[:5])
                param_name = names[0] if names else f"param_index_{idx}"
                raise ValueError(
                    "checkpoint optimizer state is incomplete for current "
                    f"parameters: {param_name} missing {preview_suffixes}"
                )
            param_state: dict[str, Any] = {}
            for suffix in suffixes:
                source_key = next(
                    (f"state.{name}.{suffix}" for name in names if f"state.{name}.{suffix}" in state_dict),
                    None,
                )
                if source_key is not None:
                    param_state[suffix] = state_dict[source_key]
            if param_state:
                loaded_state[idx] = param_state
        if missing_state_names:
            preview = ", ".join(missing_state_names[:5])
            raise ValueError(
                "checkpoint optimizer state is incomplete for current "
                f"parameters: {preview}"
            )
        current_sd["state"] = loaded_state
        _restore_flat_param_group_fields_by_current_param_order(
            state_dict, current_sd["param_groups"], param_names
        )
        optimizer.load_state_dict(current_sd)


def _restore_flat_param_group_fields_by_current_param_order(
    state_dict: dict[str, Any],
    param_groups: list[dict[str, Any]],
    param_names: list[list[str]],
) -> None:
    field_names: set[str] = set()
    for key in state_dict:
        if not key.startswith("param_groups."):
            continue
        for names in param_names:
            for name in names:
                prefix = f"param_groups.{name}."
                if key.startswith(prefix):
                    field_names.add(key[len(prefix):])

    for field_name in field_names:
        if field_name == "names":
            continue
        values_by_param: dict[int, Any] = {}
        for idx, names in enumerate(param_names):
            source_key = next(
                (
                    f"param_groups.{name}.{field_name}"
                    for name in names
                    if f"param_groups.{name}.{field_name}" in state_dict
                ),
                None,
            )
            if source_key is not None:
                values_by_param[idx] = state_dict[source_key]

        if not values_by_param:
            continue
        missing = [idx for idx in range(len(param_names)) if idx not in values_by_param]
        if missing:
            preview = ", ".join(
                (param_names[idx][0] if param_names[idx] else f"param_index_{idx}")
                for idx in missing[:5]
            )
            raise ValueError(
                f"checkpoint optimizer param_group field {field_name!r} "
                f"is incomplete for current parameters: {preview}"
            )

        for group in param_groups:
            group_values = [values_by_param[idx] for idx in group["params"]]
            first = group_values[0]
            if any(not _optimizer_group_values_equal(first, value) for value in group_values[1:]):
                raise ValueError(
                    f"checkpoint optimizer param_group field {field_name!r} "
                    "does not have one value within the current optimizer group"
                )
            group[field_name] = _optimizer_group_value_to_python(first)


def _optimizer_group_values_equal(left: Any, right: Any) -> bool:
    if torch.is_tensor(left) or torch.is_tensor(right):
        if not (torch.is_tensor(left) and torch.is_tensor(right)):
            return False
        return bool(torch.equal(left, right))
    return left == right


def _optimizer_group_value_to_python(value: Any) -> Any:
    if torch.is_tensor(value) and value.ndim == 0:
        return value.item()
    return value


def _add_tied_parameter_optimizer_state_aliases(
    state_dict: dict[str, Any],
    model_parts: list[nn.Module],
) -> dict[str, Any]:
    """Fill missing flattened optimizer-state keys for tied parameter aliases."""
    if not any(k.startswith("state.") for k in state_dict):
        return state_dict

    tied_name_sets = _get_tied_parameter_name_sets(model_parts)
    if not tied_name_sets:
        return state_dict

    augmented = dict(state_dict)
    added = 0
    for names in tied_name_sets:
        for root in ("state", "param_groups"):
            suffixes: set[str] = set()
            for name in names:
                prefix = f"{root}.{name}."
                suffixes.update(k[len(prefix):] for k in augmented if k.startswith(prefix))
            for suffix in suffixes:
                source_key = next(
                    (f"{root}.{name}.{suffix}" for name in names if f"{root}.{name}.{suffix}" in augmented),
                    None,
                )
                if source_key is None:
                    continue
                for name in names:
                    target_key = f"{root}.{name}.{suffix}"
                    if target_key not in augmented:
                        augmented[target_key] = augmented[source_key]
                        added += 1

    if added:
        logger.info(
            "[optimizer] Added %d tied-parameter optimizer state alias key(s) "
            "for checkpoint load compatibility.",
            added,
        )
    return augmented


class MuonOptimizersContainer(TiedParameterAliasOptimizersContainer):
    def __init__(
        self,
        model_parts: list[nn.Module],
        optimizer_cls: type[T],
        optimizer_kwargs: dict[str, Any],
    ) -> None:
        all_params = []
        self.optimizers = []
        self.model_parts = model_parts
        for model in self.model_parts:
            param_groups = get_default_muon_param_groups(model)
            self.optimizers.append(
                optimizer_cls(params=param_groups, **optimizer_kwargs)
            )
            for group in param_groups:
                all_params.extend(group["params"])
        self._validate_length(len(self.model_parts))
        self._post_init(all_params, optimizer_kwargs)





def build_optimizers(
    model_parts: list[nn.Module],
    job_config: JobConfig,
    ft_manager: FTManager,
) -> OptimizersContainer:
    """Create a OptimizersContainer for the given model parts and job config.

    This function creates a ``OptimizersContainer`` for the given model parts.
    ``job_config`` should define the correct optimizer name and parameters.
    This function currently supports creating ``OptimizersContainer`` and
    ``OptimizersInBackwardContainer``.

    **Note**
    Users who want to customize the optimizer behavior can create their own
    ``OptimizersContainer`` subclass and ``build_optimizers``. Passing the
    customized ``build_optimizers`` to ``TrainSpec`` will create the customized
    ``OptimizersContainer``.

    Args:
        model_parts (List[nn.Module]): List of model parts to be optimized.
        job_config (JobConfig): Job config containing the optimizer name and parameters.
    """
    optim_in_bwd = job_config.optimizer.early_step_in_backward
    if optim_in_bwd and job_config.parallelism.pipeline_parallel_degree > 1:
        raise NotImplementedError(
            "Optimizers in backward is not supported with pipeline parallelism."
        )
    name = job_config.optimizer.name
    lr = job_config.optimizer.lr
    beta1 = job_config.optimizer.beta1
    beta2 = job_config.optimizer.beta2
    eps = job_config.optimizer.eps
    weight_decay = job_config.optimizer.weight_decay

    optim_implementation = job_config.optimizer.implementation
    assert optim_implementation in ["fused", "foreach", "for-loop"]

    fused = optim_implementation == "fused"
    foreach = optim_implementation == "foreach"

    enable_muon = job_config.optimizer.enable_muon
    # TODO (alex): now it will ignore the optim_implementation
    if enable_muon:
        assert ft_manager.enabled == False and optim_in_bwd == False, "Current implementation of Muon is not compatible with FT or optim_in_bwd."
        use_distributed_muon = getattr(job_config.optimizer, 'use_distributed_muon', False)
        optimizer_kwargs = {
            "lr": lr,
            "weight_decay": weight_decay,
            "momentum": job_config.optimizer.muon_momentum,
            "adamw_betas": (beta1, beta2),
            "adamw_eps": eps,
            "use_distributed_muon": use_distributed_muon,
        }
        container = MuonOptimizersContainer(
            model_parts, Muon, optimizer_kwargs,
        )
        return container

    optimizer_kwargs = {
        "lr": lr,
        "betas": (beta1, beta2),
        "eps": eps,
        "weight_decay": weight_decay,
        "fused": fused,
        "foreach": foreach,
    }

    optimizer_classes = {
        "Adam": torch.optim.Adam,
        "AdamW": torch.optim.AdamW,
    }
    if name not in optimizer_classes:
        raise NotImplementedError(f"Optimizer {name} not added.")
    optimizer_cls = optimizer_classes[name]


    if optim_in_bwd and ft_manager.enabled:
        raise ValueError("TorchFT is not supported with optimizers in backward.")
    elif optim_in_bwd:
        container = OptimizersInBackwardContainer(
            model_parts, optimizer_cls, optimizer_kwargs
        )
    elif ft_manager.enabled:
        container = FTOptimizersContainer(
            model_parts,
            optimizer_cls,
            optimizer_kwargs,
            ft_manager.manager,
            use_ft_optimizer=job_config.fault_tolerance.semi_sync_method is None,
        )
    else:
        container = TiedParameterAliasOptimizersContainer(
            model_parts, optimizer_cls, optimizer_kwargs
        )
    return container
