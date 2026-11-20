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

# from .muon_v1 import Muon
from .muon_v2 import Muon, get_default_muon_param_groups, default_is_muon
from .hyperball import (
    collect_hyperball_param_records,
    make_hyperball_step_post_hook,
)

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=Optimizer)


# ---------------------------------------------------------------------------
# Decoupled-optimizer attribute names on each parameter.
#
# When --optimizer.decouple_aux is enabled, the trainer keeps two persistent
# gradient buffers per parameter (accumulated across micro-batches):
#   - p.grad_lm   : gradient of the LM-side objective (CE + orth contribution)
#   - p.grad_aux  : gradient of the raw aux loss (no aux_loss_coef applied yet)
# The aux_loss_coef is applied at update-combination time, not at the gradient
# stage, so optimizer state (Adam moments, Muon momentum buffers) tracks the
# raw aux gradient direction.
# ---------------------------------------------------------------------------
GRAD_LM_ATTR = "grad_lm"
GRAD_AUX_ATTR = "grad_aux"

# Substring used to identify "router" parameters whose update should be
# influenced by the auxiliary loss. We use a string-FQN match (".router.")
# to be consistent with the existing ``router_use_adamw`` filter applied
# inside ``MuonOptimizersContainer``. The aux loss for switch / Lyapunov /
# expert_div is mathematically defined over routing decisions, so its update
# is only meaningful on router weights; clipping the aux update to those
# parameters is both correct (under that interpretation) and dramatically
# cheaper than the full-param implementation (router params are typically
# <1% of total).
ROUTER_NAME_SUBSTR = ".router."


def _is_router_param_name(name: str) -> bool:
    return ROUTER_NAME_SUBSTR in name


def _collect_router_params(model: nn.Module) -> list[nn.Parameter]:
    """Return the list of trainable router parameters for ``model``.

    A parameter is treated as "router" if its fully-qualified name contains
    ``".router."``. This matches the FQN convention used by
    :func:`_build_muon_param_groups_for_model` (``router_use_adamw`` filter).
    """
    return [
        p
        for name, p in model.named_parameters()
        if p.requires_grad and _is_router_param_name(name)
    ]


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


# FQN substring identifying the geometric-router low-rank routing projection
# weight (GeometricPowerRouter.proj, the X-MoE d_e matrix). Used to optionally
# split that weight into its own Muon group so it can train at a scaled LR.
GEO_PROJ_NAME_SUBSTR = "geo_router.proj."


def _split_geo_proj_muon_group(groups, proj_lr):
    """Pull the geometric-router projection weight(s) out of the ``use_muon``
    group into a dedicated ``use_muon`` group carrying an explicit ``lr``.

    Returns a new groups list (the input is not mutated). No-op (returns the
    groups unchanged) when no projection params are present, e.g. on configs
    without the X-MoE routing projection.

    The split keeps the projection on Muon's Newton–Schulz path; only its
    nominal ``lr`` differs. torchtitan's ``LambdaLR`` captures each group's
    ``initial_lr`` and scales by a single schedule lambda, so the projection
    follows the identical warmup/stable/decay SHAPE at ``proj_lr`` peak.
    """
    new_groups: list[dict[str, Any]] = []
    proj_params: list[nn.Parameter] = []
    proj_names: list[str] = []
    for g in groups:
        if not g.get("use_muon", False) or "names" not in g:
            new_groups.append(g)
            continue
        kept_params: list[nn.Parameter] = []
        kept_names: list[str] = []
        for p, n in zip(g["params"], g["names"]):
            if GEO_PROJ_NAME_SUBSTR in n:
                proj_params.append(p)
                proj_names.append(n)
            else:
                kept_params.append(p)
                kept_names.append(n)
        new_g = {k: v for k, v in g.items() if k not in ("params", "names")}
        new_g["params"] = kept_params
        new_g["names"] = kept_names
        new_groups.append(new_g)
    if proj_params:
        new_groups.append({
            "params": proj_params,
            "names": proj_names,
            "use_muon": True,
            "lr": proj_lr,
        })
        logger.info(
            "[optimizer] Geometric-router projection split into its own Muon "
            "group: %d param(s) at lr=%g (names: %s).",
            len(proj_params), proj_lr, ", ".join(proj_names),
        )
    else:
        logger.warning(
            "[optimizer] geo_proj_lr_mult requested but no params matched FQN "
            "substring %r; projection LR multiplier is a no-op.",
            GEO_PROJ_NAME_SUBSTR,
        )
    return new_groups


def _build_muon_param_groups_for_model(
    model: nn.Module,
    *,
    geo_proj_lr_mult: float = 1.0,
    base_lr: float | None = None,
):
    """Return Muon-aware param groups for a single model, honouring
    ``router_use_adamw`` / ``expert_use_adamw`` on the model config.

    When ``geo_proj_lr_mult != 1.0`` and ``base_lr`` is provided, the
    geometric-router projection weight is split into its own Muon group with
    ``lr = base_lr * geo_proj_lr_mult`` (see :func:`_split_geo_proj_muon_group`).
    """
    _config = getattr(model, 'config', None)
    router_use_adamw = getattr(_config, 'router_use_adamw', False)
    expert_use_adamw = getattr(_config, 'expert_use_adamw', False)

    def _make_is_muon(router_adamw, expert_adamw):
        def _is_muon(name, x):
            if not default_is_muon(name, x):
                return False
            if router_adamw and ".router." in name:
                return False
            if expert_adamw and (".c_fc." in name or ".c_proj." in name):
                return False
            return True
        return _is_muon

    is_muon_func = _make_is_muon(router_use_adamw, expert_use_adamw)
    groups = get_default_muon_param_groups(model, is_muon_func)
    if geo_proj_lr_mult != 1.0 and base_lr is not None:
        groups = _split_geo_proj_muon_group(groups, base_lr * geo_proj_lr_mult)
    return groups


def _aux_param_groups_router_only(
    model: nn.Module,
    router_params: list[nn.Parameter],
    optimizer_kwargs: dict[str, Any],
    *,
    is_muon: bool,
) -> list[dict[str, Any]]:
    """Build optimizer param groups containing **only** the router params.

    For the AdamW path this is a single group ``[{"params": router_params}]``.

    For the Muon hybrid this needs to honour ``router_use_adamw``: when set,
    router params should be optimized with the AdamW branch of the Muon
    hybrid (matching the standard-path semantics). When unset, router params
    (which are 2-D matrices) go through the Muon branch.

    The returned groups must mirror the structure produced by
    :func:`get_default_muon_param_groups` exactly: TWO groups (Muon-branch
    and AdamW-branch), each carrying ``params``, ``use_muon`` and -- for the
    Muon group -- a parallel ``names`` list. ``Muon._step_muon`` reads
    ``group["names"]`` to drive its distributed-Muon code path, so we must
    populate it even when there is only a single 2-D router weight.
    """
    if not is_muon:
        return [{"params": list(router_params)}]

    _config = getattr(model, "config", None)
    router_use_adamw = getattr(_config, "router_use_adamw", False)

    # Build (param, fqn) pairs for routers in a stable order so we can emit
    # the parallel `names` list that Muon expects on the Muon-branch group.
    router_id_set = {id(p) for p in router_params}
    router_named: list[tuple[str, nn.Parameter]] = [
        (n, p)
        for n, p in model.named_parameters()
        if id(p) in router_id_set
    ]

    if router_use_adamw:
        muon_named = []
        adamw_params = [p for _, p in router_named]
    else:
        muon_named = router_named
        adamw_params = []

    return [
        {
            "params": [p for _, p in muon_named],
            "names": [n for n, _ in muon_named],
            "use_muon": True,
        },
        {
            "params": adamw_params,
            "use_muon": False,
        },
    ]


class MuonOptimizersContainer(TiedParameterAliasOptimizersContainer):
    def __init__(
        self,
        model_parts: list[nn.Module],
        optimizer_cls: type[T],
        optimizer_kwargs: dict[str, Any],
        *,
        geo_proj_lr_mult: float = 1.0,
        base_lr: float | None = None,
    ) -> None:
        all_params = []
        self.optimizers = []
        self.model_parts = model_parts
        for model in self.model_parts:
            # Check if router params should use AdamW instead of Muon
            # (useful for MoE: aux_loss optimized by AdamW, main model by Muon)
            param_groups = _build_muon_param_groups_for_model(
                model,
                geo_proj_lr_mult=geo_proj_lr_mult,
                base_lr=base_lr,
            )
            self.optimizers.append(
                optimizer_cls(params=param_groups, **optimizer_kwargs)
            )
            for group in param_groups:
                all_params.extend(group["params"])
        self._validate_length(len(self.model_parts))
        self._post_init(all_params, optimizer_kwargs)


class DecoupledOptimizersContainer(OptimizersContainer):
    """Wraps two parallel sub-optimizers (LM and aux) per model part.

    Notes:
        - The aux-side optimizer uses ``weight_decay=0`` regardless of the
          ``optimizer.weight_decay`` setting (aux loss is a regularizer; we
          don't want to apply WD twice).
        - ``self.optimizers`` exposes the **concatenation** of LM and aux
          optimizers so that the parent class' checkpointing machinery saves
          both sets of moments / momentum buffers automatically.
        - ``step()`` is overridden to raise: callers must use
          ``decoupled_step(aux_loss_coef)`` instead, which is invoked by the
          trainer in place of the normal ``optimizers.step()``.
    """

    def __init__(
        self,
        model_parts: list[nn.Module],
        optimizer_cls: type[T],
        optimizer_kwargs: dict[str, Any],
        is_muon: bool,
    ) -> None:
        all_params: list[nn.Parameter] = []
        self.model_parts = model_parts
        self._is_muon = is_muon

        # Aux sub-optimizer: zero out weight decay so the aux update path is a
        # pure (Muon | AdamW) step driven only by the aux gradient.
        aux_kwargs = dict(optimizer_kwargs)
        aux_kwargs["weight_decay"] = 0.0

        self._lm_optimizers: list[Optimizer] = []
        self._aux_optimizers: list[Optimizer] = []
        # Per-model lists used during decoupled_step (cached at init):
        #   - _router_params_per_model: the (router-only) params the aux
        #     optimizer mutates and which receive the aux contribution at the
        #     update-combination stage.
        #   - _router_param_id_set_per_model: O(1) "is this param a router?"
        #     lookup for the trainer's grad-routing helpers.
        #   - _all_trainable_params_per_model: the full-param set used by the
        #     LM optimizer.
        self._router_params_per_model: list[list[nn.Parameter]] = []
        self._router_param_id_set_per_model: list[set[int]] = []
        self._all_trainable_params_per_model: list[list[nn.Parameter]] = []

        for model in self.model_parts:
            router_params = _collect_router_params(model)
            self._router_params_per_model.append(router_params)
            self._router_param_id_set_per_model.append({id(p) for p in router_params})
            self._all_trainable_params_per_model.append(
                [p for p in model.parameters() if p.requires_grad]
            )

            if is_muon:
                # LM side: full param groups (Muon-aware partitioning of the
                # whole model).
                lm_groups = _build_muon_param_groups_for_model(model)
                # Aux side: router params only. Routers are 2-D matrices, so by
                # default they would be Muon-eligible; respect the same
                # router_use_adamw / expert_use_adamw filter the LM side uses
                # (so e.g. router_use_adamw=True puts router params in AdamW
                # for both the LM and aux sub-optimizers, matching the
                # standard-path behaviour).
                aux_groups = _aux_param_groups_router_only(
                    model, router_params, optimizer_kwargs, is_muon=True,
                )
            else:
                lm_groups = [{"params": self._all_trainable_params_per_model[-1]}]
                aux_groups = [{"params": list(router_params)}]

            self._lm_optimizers.append(optimizer_cls(params=lm_groups, **optimizer_kwargs))
            # Skip building an aux optimizer when there are no router params
            # (e.g. dense baseline). decoupled_step will short-circuit.
            if any(len(g["params"]) > 0 for g in aux_groups):
                self._aux_optimizers.append(optimizer_cls(params=aux_groups, **aux_kwargs))
            else:
                # Push a dummy entry to keep _aux_optimizers parallel with
                # _lm_optimizers; we'll skip it at step time.
                self._aux_optimizers.append(None)  # type: ignore[arg-type]

            for group in lm_groups:
                all_params.extend(group["params"])

        # Expose to parent class for checkpointing / zero_grad / etc.
        self.optimizers = self._lm_optimizers + [
            o for o in self._aux_optimizers if o is not None
        ]
        self._validate_length(len(self.optimizers))
        self._post_init(all_params, optimizer_kwargs)

        if logger.isEnabledFor(logging.INFO):
            n_router = sum(len(rs) for rs in self._router_params_per_model)
            n_total = sum(
                len(ps) for ps in self._all_trainable_params_per_model
            )
            logger.info(
                "[optimizer] DecoupledOptimizersContainer: aux update is "
                "RESTRICTED to router params (%d / %d trainable params; "
                "matched on FQN substring %r). Non-router params are updated "
                "by the LM optimizer only.",
                n_router, n_total, ROUTER_NAME_SUBSTR,
            )

    # ---- Public helpers consumed by the trainer --------------------------
    def is_aux_param(self, p: nn.Parameter, model_idx: int = 0) -> bool:
        """Return True iff ``p`` is a router (aux-tracked) parameter."""
        return id(p) in self._router_param_id_set_per_model[model_idx]

    def aux_params(self, model_idx: int) -> list[nn.Parameter]:
        return self._router_params_per_model[model_idx]

    def all_aux_params(self) -> list[nn.Parameter]:
        return [p for ps in self._router_params_per_model for p in ps]

    # ---- Disable the default step path: callers must use decoupled_step ----
    def step(self, *args, **kwargs):  # type: ignore[override]
        raise RuntimeError(
            "DecoupledOptimizersContainer.step() must not be called directly. "
            "Use decoupled_step(aux_loss_coef) instead."
        )

    @torch.no_grad()
    def decoupled_step(self, aux_loss_coef: float) -> None:
        """Apply the decoupled update for one optimizer step.

        Procedure (per model part):
          1. (Router params only) Snapshot ``p.data`` into ``p_orig``.
          2. Move ``p.grad_lm -> p.grad`` for ALL trainable params and run
             ``lm_optimizer.step()``. Non-router params are now in their
             final post-step state ``p_orig_lm - delta_lm``; for router params
             we read out ``delta_lm_router = p_orig - p.data``.
          3. (Router params only) Restore ``p.data = p_orig``.
          4. Move ``p.grad_aux -> p.grad`` for router params and run
             ``aux_optimizer.step()`` (which only knows about router params).
             Read ``delta_aux = p_orig - p.data``.
          5. (Router params only) Combine:
             ``p.data = p_orig - delta_lm_router - aux_loss_coef * delta_aux``.

        Non-router params therefore receive the standard ``p <- p - delta_lm``
        update, identical to the coupled path *for those params*. The
        decoupling only differs from the coupled path on the router weights,
        which is mathematically faithful to "the auxiliary loss only steers
        the router".

        ``aux_loss_coef`` is applied at this combination stage (not at the
        gradient stage) so that optimizer state (e.g. Adam's v, Muon's
        momentum buffer) tracks the raw aux gradient direction.
        """
        for model_idx, _model in enumerate(self.model_parts):
            lm_opt = self._lm_optimizers[model_idx]
            aux_opt = self._aux_optimizers[model_idx]
            router_params = self._router_params_per_model[model_idx]
            all_params = self._all_trainable_params_per_model[model_idx]

            # ---- Stage 1: snapshot router weights only -----------------
            router_originals = [p.data.clone() for p in router_params]

            # ---- Stage 2: LM step over ALL trainable params ------------
            # Move grad_lm -> p.grad for every trainable param. Trainer
            # populated grad_lm during the LM backward; if it's missing
            # (param had no LM grad this step, e.g. unused submodule), feed
            # zeros so the optimizer's bookkeeping advances consistently.
            for p in all_params:
                gl = getattr(p, GRAD_LM_ATTR, None)
                if gl is not None:
                    p.grad = gl
                else:
                    p.grad = torch.zeros_like(p)
            lm_opt.step()

            # Read out delta_lm only for router params (non-router params
            # are already in their final post-step state and we don't touch
            # them again).
            deltas_lm_router = [
                ro - rp.data for ro, rp in zip(router_originals, router_params)
            ]

            # ---- Stage 3: restore router weights -----------------------
            for ro, rp in zip(router_originals, router_params):
                rp.data.copy_(ro)

            # ---- Stage 4: aux step over router params only -------------
            if aux_opt is not None and router_params:
                for rp in router_params:
                    ga = getattr(rp, GRAD_AUX_ATTR, None)
                    if ga is not None:
                        rp.grad = ga
                    else:
                        rp.grad = torch.zeros_like(rp)
                aux_opt.step()

                deltas_aux = [
                    ro - rp.data for ro, rp in zip(router_originals, router_params)
                ]

                # ---- Stage 5: combine on router params -----------------
                for ro, rp, d_lm, d_aux in zip(
                    router_originals, router_params, deltas_lm_router, deltas_aux,
                ):
                    rp.data.copy_(ro - d_lm - aux_loss_coef * d_aux)
            else:
                # No aux optimizer for this model: just keep the LM step
                # result on router params too.
                for ro, rp, d_lm in zip(
                    router_originals, router_params, deltas_lm_router,
                ):
                    rp.data.copy_(ro - d_lm)

    @torch.no_grad()
    def zero_decoupled_grads(self) -> None:
        """Zero the persistent ``grad_lm`` (all params) and ``grad_aux``
        (router params only) buffers, and clear ``p.grad``."""
        for model_idx, model in enumerate(self.model_parts):
            router_id_set = self._router_param_id_set_per_model[model_idx]
            for p in model.parameters():
                if not p.requires_grad:
                    continue
                gl = getattr(p, GRAD_LM_ATTR, None)
                if gl is not None:
                    gl.zero_()
                if id(p) in router_id_set:
                    ga = getattr(p, GRAD_AUX_ATTR, None)
                    if ga is not None:
                        ga.zero_()
                if p.grad is not None:
                    p.grad = None

    # ---- Checkpointing ----------------------------------------------------
    # The base ``OptimizersContainer.state_dict`` zips model_parts with
    # self.optimizers (one optimizer per model). Here we have **two**
    # optimizers per model (LM + aux), so the default zip would truncate and
    # silently drop the aux optimizers' state. Override to pair each set of
    # sub-optimizers explicitly with model_parts and namespace them so the
    # two state dicts don't collide on shared parameter FQNs.
    def state_dict(self) -> dict[str, Any]:
        try:
            from torch.distributed.checkpoint.state_dict import (
                get_optimizer_state_dict,
                StateDictOptions,
            )
        except ImportError:  # pragma: no cover - torchtitan dep is required at runtime
            return super().state_dict()

        opts = StateDictOptions(flatten_optimizer_state_dict=True)

        out: dict[str, Any] = {}
        for tag, opt_list in (("lm", self._lm_optimizers), ("aux", self._aux_optimizers)):
            for model, opt in zip(self.model_parts, opt_list):
                if opt is None:
                    # Dense baseline: no router params -> no aux optimizer.
                    continue
                sd = get_optimizer_state_dict(model, opt, options=opts)
                for k, v in sd.items():
                    out[f"decouple/{tag}/{k}"] = v
        return out

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        try:
            from torch.distributed.checkpoint.state_dict import (
                set_optimizer_state_dict,
                StateDictOptions,
            )
        except ImportError:  # pragma: no cover
            return super().load_state_dict(state_dict)

        opts = StateDictOptions(flatten_optimizer_state_dict=True)

        for tag, opt_list in (("lm", self._lm_optimizers), ("aux", self._aux_optimizers)):
            prefix = f"decouple/{tag}/"
            sub_sd = {
                k[len(prefix):]: v
                for k, v in state_dict.items()
                if k.startswith(prefix)
            }
            if not sub_sd:
                logger.warning(
                    "[optimizer] No checkpoint entries found for decouple/%s/*; "
                    "the %s sub-optimizer state will start fresh.",
                    tag, tag,
                )
                continue
            for model, opt in zip(self.model_parts, opt_list):
                if opt is None:
                    continue
                set_optimizer_state_dict(
                    model, opt, optim_state_dict=sub_sd, options=opts,
                )

def _maybe_attach_hyperball_hook(
    container: "OptimizersContainer",
    model_parts: list[nn.Module],
    job_config: JobConfig,
) -> None:
    """Collect hyperball param records and attach the post-step projection
    hook to ``container``, if ``--optimizer.enable_hyperball`` is set.

    Args:
        container: the (already-built) OptimizersContainer to attach to.
        model_parts: post-FSDP2 model parts (used to capture per-param r_init).
        job_config: parsed CLI config.
    """
    enable_hyperball = getattr(job_config.optimizer, "enable_hyperball", False)
    if not enable_hyperball:
        return
    include_3d_experts = getattr(
        job_config.optimizer, "hyperball_include_experts", True,
    )
    records = collect_hyperball_param_records(
        model_parts,
        include_3d_experts=include_3d_experts,
    )
    if not records:
        logger.warning(
            "[optimizer] enable_hyperball=True but the constrained set is "
            "empty (every constrained param was skipped). No hook attached."
        )
        return
    container.register_step_post_hook(make_hyperball_step_post_hook(records))
    container._hyperball_records = records
    logger.info(
        "[optimizer] Hyperball post-step projection ENABLED: %d constrained "
        "params, include_3d_experts=%s",
        len(records), include_3d_experts,
    )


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
    decouple_aux = getattr(job_config.optimizer, "decouple_aux", False)

    # Drop decouple_aux for aux types whose aux loss is logging-only (no
    # additive aux gradient is produced), so the flag becomes a documented
    # no-op rather than building unused state and a step() that would raise.
    if decouple_aux and len(model_parts) > 0:
        _aux_t = getattr(
            getattr(model_parts[0], "config", None), "aux_loss_type", "switch"
        )
        if _aux_t in ("loss_free", "loss_free_exploration"):
            logger.warning(
                "[optimizer] --optimizer.decouple_aux was set, but aux_loss_type=%s "
                "produces no additive aux gradient. Falling back to the standard "
                "(coupled) optimizer container; the flag is a no-op for this aux type.",
                _aux_t,
            )
            decouple_aux = False

    # Also drop decouple_aux when no router parameters exist anywhere (e.g.
    # dense baseline). The aux update is restricted to router params, so
    # without any router params there's nothing for the aux side to do.
    if decouple_aux:
        _has_any_router = any(
            len(_collect_router_params(m)) > 0 for m in model_parts
        )
        if not _has_any_router:
            logger.warning(
                "[optimizer] --optimizer.decouple_aux was set, but no router "
                "params (FQN substring %r) were found in any model part. "
                "Falling back to the standard (coupled) optimizer container.",
                ROUTER_NAME_SUBSTR,
            )
            decouple_aux = False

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
        if decouple_aux:
            logger.info(
                "[optimizer] Building DecoupledOptimizersContainer with Muon "
                "(LM + aux sub-optimizers; aux uses weight_decay=0)."
            )
            container = DecoupledOptimizersContainer(
                model_parts, Muon, optimizer_kwargs, is_muon=True,
            )
        else:
            geo_proj_lr_mult = getattr(
                job_config.optimizer, "geo_proj_lr_mult", 1.0,
            )
            if geo_proj_lr_mult != 1.0:
                logger.info(
                    "[optimizer] geo_proj_lr_mult=%g: geometric-router "
                    "projection will train at lr=%g (base lr=%g).",
                    geo_proj_lr_mult, lr * geo_proj_lr_mult, lr,
                )
            container = MuonOptimizersContainer(
                model_parts, Muon, optimizer_kwargs,
                geo_proj_lr_mult=geo_proj_lr_mult,
                base_lr=lr,
            )
        _maybe_attach_hyperball_hook(container, model_parts, job_config)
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

    if decouple_aux:
        if optim_in_bwd or ft_manager.enabled:
            raise ValueError(
                "decouple_aux is incompatible with optim_in_bwd / fault tolerance."
            )
        logger.info(
            "[optimizer] Building DecoupledOptimizersContainer with %s "
            "(LM + aux sub-optimizers; aux uses weight_decay=0).",
            name,
        )
        return DecoupledOptimizersContainer(
            model_parts, optimizer_cls, optimizer_kwargs, is_muon=False,
        )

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
    _maybe_attach_hyperball_hook(container, model_parts, job_config)
    return container
