"""Validation-only entry point for the Formal V3 checkpoint metric suite."""

from __future__ import annotations

import importlib
import json
import math
import os
import platform
import random
import re
import sqlite3
import sys
import tempfile
from collections import Counter
from pathlib import Path
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache, wraps
from typing import Any, Callable, Iterable, Mapping, Sequence

import torch
import yaml

from custom_metrics import _apply_moe_activation
from flame.formal_v3_checkpoint_metrics import (
    SUITE_MANIFEST_BASENAME,
    COMPARISON_FIELDS,
    EXACT_GLOBAL_REDUCTION_IDENTITY,
    NUMERIC_ARTIFACT_SCHEMA_VERSION,
    NUMERIC_METRIC_AXES_SCHEMA,
    REQUIRED_NUMERIC_RECORD_FIELDS,
    FrozenValidationMetricAccumulator,
    PredictionMetricAccumulator,
    OutputSimilarityMetricAccumulator,
    applicability_ledger,
    build_comparison_contract,
    _encode_group_labels,
    collect_checkpoint_diagnostics,
    finalize_persisted_suite_comparison,
    merge_rank_artifacts,
    observe_typed_route_and_dispatch,
    project_suite_headlines,
    require_layer_coverage,
    serialize_numeric_artifact,
    validate_global_artifact_envelope,
    validate_local_artifact_envelope,
    validate_numeric_record,
    write_json_artifact_atomic,
)
from flame.formal_v3_checkpoint_metrics import _VALIDATED_LOCAL
from flame.formal_v3_checkpoint_metric_data import (
    build_checkpoint_metric_dataloader,
    current_batch_provenance,
)
from flame.data import _normalize_canonical_parquet_path
from scripts.formal_v3_run_yaml import validate_checkpoint_complete


_SUITE_CONTRACT_PATH = (
    Path(__file__).resolve().parents[1]
    / "configs/formal_v3_checkpoint_metrics/metric_suite.yaml"
)

_SELECTED_CHECKPOINT_ENV = "ANONYMOUS_MOE_OSRV1_VALIDATION_CHECKPOINT_PATH"
_MANIFEST_BASENAME_ENV = "ANONYMOUS_MOE_OSRV1_VALIDATION_MANIFEST_BASENAME"
WORKFLOW_VISIBLE_IDENTITY = "anonymous-moe-open-source-resume-validation-v1"
WORKFLOW_WANDB_ENTITY = "anonymous"
WORKFLOW_WANDB_PROJECT = "reproduction"
WORKFLOW_ARTIFACT_PREFIX = "anonymous-moe-osrv1"
WORKFLOW_METHOD_COUNT = 5
WORKFLOW_EVALUATOR_RELATIVE_PATHS = (
    "flame/formal_v3_checkpoint_metric_data.py",
    "flame/formal_v3_checkpoint_metrics.py",
    "flame/formal_v3_geometric_atlas.py",
    "flame/train_anonymous_moe_open_source_resume_validation_v1_checkpoint_metrics.py",
    "flame/train_anonymous_moe_open_source_resume_validation_v1_geometric_atlas.py",
)
WORKFLOW_WANDB_JOB_TYPES = {
    "validation-smoke": "anonymous-moe-checkpoint-metrics-validation",
    "validation-full": "anonymous-moe-checkpoint-metrics-validation-full",
}
_ARTIFACT_ROLES = {
    "aux-loss-paper-aligned": {"ckptmetrics"},
    "sign-bias-original": {"ckptmetrics", "projgeom"},
    "sign-bias-sigmoid-normalized": {"ckptmetrics"},
    "online-kmeans-paper": {"ckptmetrics"},
    "deepseek-v4-flash": {"owgeom"},
    "minimax-m2-7": {"owgeom"},
}


def projected_wandb_artifact_name(method: str, role: str, attempt: str) -> str:
    if re.fullmatch(r"[0-9]{2}", attempt) is None:
        raise ValueError("W&B artifact attempt must contain exactly two digits")
    return f"{WORKFLOW_ARTIFACT_PREFIX}--{method}--{role}--a{attempt}--artifacts"


def _checkpoint_metrics_attempt(display_name: str, method: str) -> str:
    match = re.fullmatch(
        rf"{re.escape(WORKFLOW_VISIBLE_IDENTITY)}--{re.escape(method)}--.+--"
        r"checkpoint-metrics-validation--attempt-([0-9]{2})",
        display_name,
    )
    if match is None:
        raise ValueError("checkpoint-metrics display identity is invalid")
    return match.group(1)


def selected_checkpoint_path() -> str:
    path = Path(os.environ.get(_SELECTED_CHECKPOINT_ENV, ""))
    if not path.is_absolute() or re.fullmatch(r"step-[1-9][0-9]*", path.name) is None:
        raise ValueError("selected validation checkpoint must be an absolute numeric step-* directory")
    return str(path)


def selected_manifest_basename() -> str:
    value = os.environ.get(_MANIFEST_BASENAME_ENV, "")
    if Path(value).name != value or not value.endswith("--manifest.json"):
        raise ValueError("selected validation manifest must be an identity-derived basename")
    return value


def suite_job_role(job_type: str) -> str:
    for role, visible_job_type in WORKFLOW_WANDB_JOB_TYPES.items():
        if job_type == visible_job_type:
            return role
    raise ValueError("W&B job type must be a workflow checkpoint-metrics identity")


@lru_cache(maxsize=1)
def load_suite_contract() -> dict[str, Any]:
    contract = yaml.safe_load(_SUITE_CONTRACT_PATH.read_text(encoding="utf-8"))
    if not isinstance(contract, dict) or contract.get("schema_version") != 1:
        raise ValueError("checkpoint metric suite contract has an unsupported schema")
    diagnostic_sequence_id = contract.get("equivalence_diagnostic_sequence_id")
    if (
        isinstance(diagnostic_sequence_id, bool)
        or not isinstance(diagnostic_sequence_id, int)
        or diagnostic_sequence_id < 0
    ):
        raise ValueError(
            "checkpoint metric suite diagnostic sequence ID must be a nonnegative integer"
        )
    method_contracts = contract.get("method_contracts")
    if not isinstance(method_contracts, dict) or not method_contracts:
        raise ValueError("checkpoint metric suite has no method contracts")
    runtime_compatibility = contract.get("runtime_compatibility")
    required_runtime_compatibility_fields = {
        "hardware_class",
        "python_abi",
        "torch_release",
        "cuda_major",
    }
    if not isinstance(runtime_compatibility, dict) or set(
        runtime_compatibility
    ) != required_runtime_compatibility_fields:
        raise ValueError(
            "checkpoint metric suite runtime compatibility contract is incomplete"
        )
    required_method_fields = {
        "family",
        "model_config",
        "checkpoint_path",
        "route_module",
        "route_attribute",
        "dispatch_module",
        "dispatch_attribute",
        "dispatch_kind",
        "score_extractor",
        "score_representation",
    }
    for method in method_contracts:
        record = method_contracts[method]
        if not isinstance(record, dict):
            raise ValueError(f"method contract must be a mapping: {method}")
        missing = required_method_fields.difference(record)
        if missing:
            raise ValueError(
                f"method contract is missing required fields for {method}: {sorted(missing)}"
            )
    return contract


VALIDATION_SUMMARY_FIELDS = (
    "val/loss_numerator",
    "val/shifted_target_count",
    "val/lm_loss",
    "val/perplexity",
    "val/aux_loss",
    "val/tokens_evaluated",
    "val/num_batches",
    "val/wall_time_sec",
    "val/throughput_targets_per_sec",
)

GLOBAL_VALIDATION_SEMANTIC_FIELDS = (
    "val/loss_numerator",
    "val/shifted_target_count",
    "val/lm_loss",
    "val/perplexity",
    "val/aux_loss",
    "val/tokens_evaluated",
    "val/num_batches",
)

PERSISTED_STAGE_COMMON_FIELDS = (
    "schema_version",
    "world_size",
    "method",
    "family",
    "display_name",
    "service_run_id",
    "job_type",
    "output_root",
    "expected_layers",
    "required_controls",
    "target_count",
    "probe_tokens",
    "top_k",
    "window_tokens",
    "bad_window_mard_thresholds",
    "lexical_min_token_count",
    "checkpoint_path",
    "manifest_path",
    "manifest_files",
    "tokenizer_path",
    "tokenizer_configuration",
    "evaluator_identity",
    "runtime_provenance",
)

DISTRIBUTED_PHASE_IDS = (
    "CUSTOM_METRIC_PREFLIGHT",
    "CUSTOM_METRIC_SCHEDULE_VALIDATE",
    "CUSTOM_METRIC_POSTPROCESS",
    "OBSERVER_POST_FORWARD_VALIDATE",
    "EQUIVALENCE_LOCAL_WRITE",
    "EQUIVALENCE_GATHER",
    "EQUIVALENCE_ROOT_WRITE",
    "LOCAL_FINALIZE",
    "LOCAL_ENVELOPE_VALIDATE",
    "GATHER_RANK_ARTIFACTS",
    "RANK0_MERGE_VALIDATE",
    "POPULATION_STORE_CLOSE",
    "LOCAL_SERIALIZE_WRITE",
    "RANK0_SERIALIZE_WRITE",
    "RANK0_MANIFEST_WANDB",
    "HISTORICAL_LOGGER_WRITE",
    "VALIDATION_CLEANUP_OUTCOME",
    "WANDB_CLOSE",
)


class DistributedPhaseError(RuntimeError):
    def __init__(self, phase_id: str, canonical_error: Mapping[str, Any]) -> None:
        self.phase_id = str(phase_id)
        self.canonical_error = dict(canonical_error)
        super().__init__(
            f"distributed phase {self.phase_id} failed on rank "
            f"{self.canonical_error.get('rank')}: "
            f"{self.canonical_error.get('error_class')}: "
            f"{self.canonical_error.get('error_message')}"
        )


def canonical_phase_decision(
    *, phase_id: str, outcomes: Iterable[Mapping[str, Any]], root_only: bool = False
) -> dict[str, Any]:
    records = [dict(value) for value in outcomes]
    if not records:
        raise ValueError("distributed phase outcomes are empty")
    if any(record.get("phase_id") != phase_id for record in records):
        raise ValueError("distributed phase IDs differ across ranks")
    if root_only:
        considered = [record for record in records if int(record.get("rank", -1)) == 0]
        if len(considered) != 1:
            raise ValueError("root-only phase requires exactly one rank-zero outcome")
    else:
        considered = records
    failures = sorted(
        (record for record in considered if not bool(record.get("ok"))),
        key=lambda record: int(record.get("rank", -1)),
    )
    if not failures:
        return {"phase_id": phase_id, "ok": True, "canonical_error": None}
    failed = failures[0]
    return {
        "phase_id": phase_id,
        "ok": False,
        "canonical_error": {
            "rank": int(failed.get("rank", -1)),
            "error_class": str(failed.get("error_class", "PhaseFailure")),
            "error_message": str(failed.get("error_message", "phase outcome reported failure")),
        },
    }


def run_distributed_phase(
    *,
    phase_id: str,
    local_work: Callable[[], Any],
    root_only: bool = False,
    broadcast_payload: bool = False,
) -> Any:
    """Run failure-prone local/root work and make one common distributed decision."""
    distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
    rank = torch.distributed.get_rank() if distributed else 0
    world_size = torch.distributed.get_world_size() if distributed else 1
    payload: Any = None
    try:
        if not root_only or rank == 0:
            payload = local_work()
        local = {
            "phase_id": str(phase_id),
            "rank": rank,
            "ok": True,
            "error_class": None,
            "error_message": None,
            "payload_present": payload is not None,
        }
    except BaseException as error:
        local = {
            "phase_id": str(phase_id),
            "rank": rank,
            "ok": False,
            "error_class": type(error).__name__,
            "error_message": str(error),
            "payload_present": False,
        }
    outcomes: list[Any] = [None] * world_size
    if distributed:
        torch.distributed.all_gather_object(outcomes, local)
    else:
        outcomes[0] = local
    decision_holder: list[Any] = [None]
    if rank == 0:
        decision_holder[0] = canonical_phase_decision(
            phase_id=str(phase_id), outcomes=outcomes, root_only=root_only
        )
    if distributed:
        torch.distributed.broadcast_object_list(decision_holder, src=0)
    decision = decision_holder[0]
    if not decision["ok"]:
        raise DistributedPhaseError(str(phase_id), decision["canonical_error"])
    if root_only and broadcast_payload:
        payload_holder = [payload if rank == 0 else None]
        if distributed:
            torch.distributed.broadcast_object_list(payload_holder, src=0)
        payload = payload_holder[0]
    return payload


def gather_phase_payloads_to_root(*, phase_id: str, payload: Any) -> list[Any] | None:
    """Gather payloads only after every rank reports the phase precondition passed."""
    distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
    rank = torch.distributed.get_rank() if distributed else 0
    world_size = torch.distributed.get_world_size() if distributed else 1
    run_distributed_phase(phase_id=phase_id, local_work=lambda: None)
    gathered: list[Any] | None = [None] * world_size if rank == 0 else None
    if distributed:
        torch.distributed.gather_object(payload, gathered, dst=0)
    else:
        assert gathered is not None
        gathered[0] = payload
    return gathered


def run_validation_cleanup_phase(
    *,
    validation_error: BaseException | None,
    cleanup_actions: Iterable[Callable[[], Any]],
) -> None:
    """Attempt every local cleanup, then publish one canonical rank outcome."""
    cleanup_errors: list[BaseException] = []
    for action in cleanup_actions:
        try:
            action()
        except BaseException as error:
            cleanup_errors.append(error)
    first_outcome = validation_error or (cleanup_errors[0] if cleanup_errors else None)

    def validate_cleanup_outcome() -> dict[str, int]:
        if first_outcome is not None:
            raise first_outcome
        return {"cleanup_error_count": 0}

    run_distributed_phase(
        phase_id="VALIDATION_CLEANUP_OUTCOME",
        local_work=validate_cleanup_outcome,
    )


def build_canonical_collective_schedule(
    *, expected_layers: Iterable[str], metric_keys: Iterable[str]
) -> dict[str, Any]:
    layers = tuple(sorted({str(value) for value in expected_layers}, key=int))
    if not layers:
        raise ValueError("canonical collective schedule requires model layers")
    keys = {str(value) for value in metric_keys}
    observed_layers = {
        str(int(match.group(1)))
        for key in keys
        for match in re.finditer(r"(?:^|/)layer_(\d+)(?:/|$)", key)
    }
    unexpected_layers = observed_layers.difference(layers)
    if unexpected_layers:
        raise ValueError(
            "custom metric keys reference layers outside the canonical model schedule: "
            f"{sorted(unexpected_layers, key=int)}"
        )

    def metric_key_sort_key(key: str) -> str:
        return re.sub(
            r"(?<=layer_)(\d+)",
            lambda match: f"{int(match.group(1)):020d}",
            key,
        )

    ordered_keys = tuple(sorted(keys, key=metric_key_sort_key))
    return {
        "layers": layers,
        "metric_keys": ordered_keys,
        "layer_reductions": tuple(
            {"layer": layer, "fields": ("assignment_counts", "routed_tokens", "score_sum", "score_sq_sum", "score_count")}
            for layer in layers
        ),
        "metric_reductions": tuple(
            {"key": key, "fields": ("sum", "count")} for key in keys
        ),
    }


class CanonicalProvenanceSidecar:
    """Metadata-only identity lookup; tokenization and packing stay canonical."""

    def __init__(self, *, records: Mapping[str, Mapping[str, Any]]) -> None:
        self._records = {str(key): dict(value) for key, value in records.items()}

    def lookup(self, identities: Iterable[str]) -> dict[str, list[Any]]:
        ordered = [str(value) for value in identities]
        if len(ordered) != len(set(ordered)) or any(value not in self._records for value in ordered):
            raise ValueError("canonical provenance identity lookup is incomplete or duplicated")
        fields = ("document_id", "category", "original_document_length")
        return {
            field: [self._records[identity][field] for identity in ordered]
            for field in fields
        }


@contextmanager
def install_read_only_metric_observers(
    *, family: str, model_parts: Iterable[Any], kernel_owners: Iterable[Any]
):
    """Read-only outer seam: never pin kernels or roll model state back."""
    del model_parts, kernel_owners
    if family not in {"formal_v1", "paper_aligned", "formal_v3"}:
        raise ValueError("unknown checkpoint metric family")
    yield


@contextmanager
def canonical_validation_fla_rmsnorm_schedule():
    """Use one existing fused residual-RMSNorm schedule for suite validation."""
    layernorm = importlib.import_module("fla.modules.layernorm")
    autotuner = layernorm.layer_norm_fwd_kernel1
    canonical_configs = list(autotuner.configs)
    if len(canonical_configs) != 1:
        raise RuntimeError("FLA residual-RMSNorm has no unique active config")
    canonical_config = canonical_configs[0]
    original_run = autotuner.run

    @wraps(original_run)
    def run(*args: Any, **kwargs: Any) -> Any:
        call = dict(zip(autotuner.arg_names, args, strict=False))
        call.update(kwargs)
        if (
            bool(call.get("IS_RMS_NORM"))
            and bool(call.get("HAS_RESIDUAL"))
            and bool(call.get("STORE_RESIDUAL_OUT"))
        ):
            original_configs = autotuner.configs
            autotuner.configs = [canonical_config]
            try:
                return original_run(*args, **kwargs)
            finally:
                autotuner.configs = original_configs
        return original_run(*args, **kwargs)

    autotuner.run = run
    try:
        yield
    finally:
        autotuner.run = original_run


@dataclass(frozen=True)
class FamilyObserverDescriptor:
    family: str
    route_module: str
    route_attribute: str
    dispatch_module: str
    dispatch_attribute: str
    dispatch_kind: str
    score_extractor: str
    score_representation: str
    typed_endpoints: tuple[str, ...]
    calls_original_once: bool = True
    returns_original_result: bool = True


def resolve_family_observer(method: str, contract: Mapping[str, Any]) -> FamilyObserverDescriptor:
    record = contract.get("method_contracts", {}).get(method)
    if not isinstance(record, Mapping):
        raise ValueError("method is not present in the immutable suite manifest")
    return FamilyObserverDescriptor(
        family=str(record["family"]),
        route_module=str(record["route_module"]),
        route_attribute=str(record["route_attribute"]),
        dispatch_module=str(record["dispatch_module"]),
        dispatch_attribute=str(record["dispatch_attribute"]),
        dispatch_kind=str(record["dispatch_kind"]),
        score_extractor=str(record["score_extractor"]),
        score_representation=str(record["score_representation"]),
        typed_endpoints=("historical_pes", "authoritative_router", "authoritative_dispatch"),
    )


def build_route_score_extractor(
    descriptor: FamilyObserverDescriptor,
) -> Callable[[tuple[Any, ...], dict[str, Any], Any], tuple[Any, Any, str]]:
    """Read full scores from one manifest-selected route result without rerouting."""
    extractor_name = descriptor.score_extractor
    convention = f"{extractor_name}/{descriptor.score_representation}"

    def required_bias(owner: Any, attribute: str) -> torch.Tensor:
        bias = getattr(owner, attribute, None)
        if not isinstance(bias, torch.Tensor):
            raise RuntimeError(f"typed route result is missing {attribute}")
        return bias

    def extract(
        args: tuple[Any, ...], kwargs: dict[str, Any], result: Any
    ) -> tuple[Any, Any, str]:
        if extractor_name == "fused_softmax":
            raise RuntimeError("fused Top-K scores are owned by the fused dispatch adapter")
        if extractor_name == "layer_metrics_softmax":
            scores = result[2]["_scores"]
            return scores, scores, convention
        if extractor_name == "layer_metrics_additive_bias":
            metrics = result[2]
            base = metrics["_scores"]
            moe = kwargs.get("moe", args[1] if len(args) > 1 else None)
            bias = required_bias(moe, "_block_expert_bias")
            return base, base + bias.to(device=base.device, dtype=base.dtype).unsqueeze(0), convention
        if extractor_name == "geometric_selection_minus_bias":
            metrics = result[1]
            selection = metrics["_logits"]
            geo_router = kwargs.get("geo_router", args[0] if args else None)
            bias = required_bias(geo_router, "bias")
            return (
                selection - bias.to(device=selection.device, dtype=selection.dtype).unsqueeze(0),
                selection,
                convention,
            )
        if extractor_name == "hybrid_v3_result_additive_bias":
            base = result[2]
            bias = kwargs.get("learned_bias", args[2] if len(args) > 2 else None)
            if not isinstance(bias, torch.Tensor):
                raise RuntimeError("typed hybrid route result is missing learned_bias")
            return base, base + bias.to(device=base.device, dtype=base.dtype).unsqueeze(0), convention
        raise ValueError(f"unknown typed route score extractor: {extractor_name!r}")

    return extract


def canonicalize_metric_accumulators(
    *, rank_accumulators: Iterable[Mapping[str, Iterable[float]]]
) -> dict[str, tuple[tuple[float, int], ...]]:
    """Represent every rank on one deterministic metric-key schedule."""
    records = [
        {
            str(key): tuple(float(value) for value in values)
            for key, values in record.items()
        }
        for record in rank_accumulators
    ]
    keys = sorted({str(key) for record in records for key in record})
    return {
        key: tuple(
            (float(sum(record.get(key, ()))), len(record.get(key, ())))
            for record in records
        )
        for key in keys
    }


def canonical_distributed_metric_values(
    *,
    custom_metric_accumulators: Mapping[str, Iterable[float]],
    device: torch.device,
    group: Any,
    last_value_prefixes: Iterable[str],
    expected_layers: Iterable[str],
) -> dict[str, float]:
    """Reduce every observed custom metric on one global key schedule."""
    prefixes = tuple(str(value) for value in last_value_prefixes)

    def prepare_local() -> dict[str, Any]:
        prepared: dict[str, tuple[float, int]] = {}
        for raw_key, raw_values in custom_metric_accumulators.items():
            key = str(raw_key)
            values = tuple(float(value) for value in raw_values)
            if not values:
                continue
            if key.startswith(prefixes):
                prepared[key] = (values[-1], 1)
            else:
                prepared[key] = (float(sum(values)), len(values))
        layers = tuple(sorted({str(value) for value in expected_layers}, key=int))
        if not layers:
            raise ValueError("canonical custom metric schedule requires model layers")
        return {"values": prepared, "layers": layers}

    local = run_distributed_phase(
        phase_id="CUSTOM_METRIC_PREFLIGHT", local_work=prepare_local
    )
    distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
    world_size = torch.distributed.get_world_size() if distributed else 1
    schedule_inputs: list[Any] = [None] * world_size
    local_values = local["values"]
    local_schedule_input = {
        "layers": local["layers"],
        "keys": tuple(sorted(local_values)),
    }
    if distributed:
        torch.distributed.all_gather_object(
            schedule_inputs, local_schedule_input, group=group
        )
    else:
        schedule_inputs[0] = local_schedule_input

    def validate_schedule() -> dict[str, Any]:
        layer_schedules = {
            tuple(str(layer) for layer in record["layers"])
            for record in schedule_inputs
        }
        if len(layer_schedules) != 1:
            raise ValueError("canonical model layer schedules differ across ranks")
        return build_canonical_collective_schedule(
            expected_layers=next(iter(layer_schedules)),
            metric_keys={
                str(key) for record in schedule_inputs for key in record["keys"]
            },
        )

    schedule = run_distributed_phase(
        phase_id="CUSTOM_METRIC_SCHEDULE_VALIDATE", local_work=validate_schedule
    )
    canonical_keys = schedule["metric_keys"]
    reduced: dict[str, float] = {}
    for key in canonical_keys:
        local_sum, local_count = local_values.get(key, (0.0, 0))
        pair = torch.tensor(
            (float(local_sum), float(local_count)),
            dtype=torch.float64,
            device=device,
        )
        if distributed:
            torch.distributed.all_reduce(
                pair, op=torch.distributed.ReduceOp.SUM, group=group
            )
        global_count = int(pair[1].item())
        if global_count <= 0:
            raise RuntimeError(f"canonical custom metric has no observations: {key}")
        reduced[key] = float(pair[0].item() / global_count)
    return reduced


def aggregate_historical_metrics_on_canonical_schedule(
    *,
    original_aggregate_custom_metrics: Callable[..., Mapping[str, Any]],
    custom_metric_accumulators: Mapping[str, Iterable[float]],
    parallel_dims: Any,
    world_mesh: Any,
    device: torch.device,
    expected_layers: Iterable[str],
    last_value_prefixes: Iterable[str],
    keep_per_layer_router_bias: bool = False,
    prefix: str = "",
) -> dict[str, Any]:
    """Run collectives on one fixed schedule, then historical pure postprocessing."""
    any_dp = bool(
        parallel_dims.dp_replicate_enabled
        or parallel_dims.dp_shard_enabled
        or parallel_dims.cp_enabled
    )
    group = world_mesh["dp_cp"].get_group() if any_dp else None
    global_values = canonical_distributed_metric_values(
        custom_metric_accumulators=custom_metric_accumulators,
        device=device,
        group=group,
        last_value_prefixes=last_value_prefixes,
        expected_layers=expected_layers,
    )

    class CollectiveFreeParallelDims:
        dp_replicate_enabled = False
        dp_shard_enabled = False
        cp_enabled = False

        def __getattr__(self, name: str) -> Any:
            return getattr(parallel_dims, name)

    return run_distributed_phase(
        phase_id="CUSTOM_METRIC_POSTPROCESS",
        local_work=lambda: original_aggregate_custom_metrics(
            custom_metric_accumulators={
                key: [value] for key, value in global_values.items()
            },
            parallel_dims=CollectiveFreeParallelDims(),
            world_mesh=world_mesh,
            device=device,
            keep_per_layer_router_bias=keep_per_layer_router_bias,
            prefix=prefix,
        ),
    )


class ForwardEquivalenceRecord:
    """Ordered, observer-only values for a frozen validation forward."""

    def __init__(
        self,
        *,
        num_experts: int,
        top_k: int,
        diagnostic_sequence_id: int | None = None,
    ) -> None:
        if num_experts <= 0 or top_k <= 0:
            raise ValueError("equivalence record dimensions must be positive")
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.diagnostic_sequence_id = diagnostic_sequence_id
        self._values: dict[str, list[Any]] = {}
        self._output_probe_chunks: list[torch.Tensor] = []
        self.dispatch_sequence: list[dict[str, Any]] = []
        self.stage_sequence: list[dict[str, Any]] = []
        self.dispatch_calls = 0
        self.dispatch_tokens = 0
        self.lm_losses: list[float] = []
        self.aux_losses: list[float] = []

    @staticmethod
    def _tensor_value(tensor: torch.Tensor | None) -> dict[str, Any] | None:
        if tensor is None:
            return None
        value = tensor.detach().contiguous().cpu()
        return {
            "dtype": str(value.dtype),
            "shape": list(value.shape),
            "values": value.tolist(),
        }

    def update_tensor(self, name: str, tensor: torch.Tensor | None) -> Any:
        if tensor is not None and name == "output_probe":
            self._output_probe_chunks.append(
                tensor.detach().contiguous().to("cpu", torch.float32).clone()
            )
        value = self._tensor_value(tensor)
        self._values.setdefault(name, []).append(value)
        return value

    def _diagnostic_sequence_tensor(
        self, tensor: torch.Tensor
    ) -> torch.Tensor | None:
        if self.diagnostic_sequence_id is None:
            return tensor
        provenance = current_batch_provenance()
        if provenance is None:
            raise RuntimeError("equivalence diagnostic has no batch provenance")
        sequence_ids = list(map(int, provenance["global_sequence_id"]))
        matching_rows = [
            row
            for row, sequence_id in enumerate(sequence_ids)
            if sequence_id == self.diagnostic_sequence_id
        ]
        if not matching_rows:
            return None
        if len(matching_rows) != 1:
            raise RuntimeError("equivalence diagnostic sequence is not unique in batch")
        token_sequences = provenance["token_id"]
        row = matching_rows[0]
        start = sum(len(sequence) for sequence in token_sequences[:row])
        stop = start + len(token_sequences[row])
        if tensor.ndim < 2:
            raise RuntimeError("equivalence diagnostic tensor has no feature dimension")
        flattened = tensor.reshape(-1, tensor.shape[-1])
        expected_tokens = sum(len(sequence) for sequence in token_sequences)
        if flattened.shape[0] != expected_tokens:
            raise RuntimeError(
                "equivalence diagnostic tensor does not match canonical batch tokens"
            )
        return flattened[start:stop]

    def output_probe(self) -> torch.Tensor:
        if not self._output_probe_chunks:
            return torch.empty((0,), dtype=torch.float32)
        return torch.cat(self._output_probe_chunks, dim=0)

    def update_text(self, name: str, values: list[str]) -> None:
        self._values.setdefault(name, []).append(list(values))

    def update_dispatch(
        self,
        *,
        layer: int,
        token_indices: torch.Tensor,
        expert_indices: torch.Tensor,
        gains: torch.Tensor,
        router_inputs: torch.Tensor | None = None,
    ) -> None:
        experts = expert_indices.detach().reshape(-1, self.top_k)
        selected_gains = gains.detach().reshape(-1, self.top_k)
        tokens = token_indices.detach().reshape(-1, self.top_k)
        if experts.shape != selected_gains.shape or tokens.shape != experts.shape:
            raise ValueError("equivalence dispatch tensors must share the Top-K shape")
        layer_tensor = torch.tensor([int(layer)], dtype=torch.int64)
        self.update_tensor("actual_dispatch_token_indices", layer_tensor)
        token_values = self.update_tensor("actual_dispatch_token_indices", tokens)
        self.update_tensor("actual_topk_indices", layer_tensor)
        expert_values = self.update_tensor("actual_topk_indices", experts)
        self.update_tensor("actual_topk_gains", layer_tensor)
        gain_values = self.update_tensor("actual_topk_gains", selected_gains)
        counts = torch.bincount(
            experts.reshape(-1).to(torch.int64), minlength=self.num_experts
        )
        self.update_tensor("actual_assignment_counts", layer_tensor)
        count_values = self.update_tensor("actual_assignment_counts", counts)
        call_values = {
            "actual_assignment_counts": count_values,
            "actual_dispatch_token_indices": token_values,
            "actual_topk_gains": gain_values,
            "actual_topk_indices": expert_values,
        }
        if router_inputs is not None:
            diagnostic_router_inputs = self._diagnostic_sequence_tensor(router_inputs)
            if diagnostic_router_inputs is not None:
                call_values["router_inputs"] = self._tensor_value(
                    diagnostic_router_inputs
                )
        self.dispatch_sequence.append(
            {
                "call": self.dispatch_calls,
                "layer": int(layer),
                "values": call_values,
            }
        )
        self.dispatch_calls += 1
        self.dispatch_tokens += int(experts.shape[0])

    def record_stage(self, *, layer: int, stage: str, tensor: torch.Tensor) -> None:
        diagnostic_tensor = self._diagnostic_sequence_tensor(tensor)
        if diagnostic_tensor is None:
            return
        self.stage_sequence.append(
            {
                "layer": int(layer),
                "stage": str(stage),
                "diagnostic_sequence_id": self.diagnostic_sequence_id,
                "value": self._tensor_value(diagnostic_tensor),
                "shape": list(diagnostic_tensor.shape),
                "source_shape": list(tensor.shape),
                "stride": list(tensor.stride()),
                "storage_offset": int(tensor.storage_offset()),
                "is_contiguous": bool(tensor.is_contiguous()),
            }
        )

    def record_losses(
        self, *, lm_loss: torch.Tensor | None, aux_loss: torch.Tensor | None
    ) -> None:
        if lm_loss is not None:
            self.lm_losses.append(float(lm_loss.detach().to(torch.float32).item()))
        if aux_loss is not None:
            self.aux_losses.append(float(aux_loss.detach().to(torch.float32).item()))

    def finalize(self) -> dict[str, Any]:
        return {
            "values": dict(sorted(self._values.items())),
            "dispatch_calls": self.dispatch_calls,
            "dispatch_tokens": self.dispatch_tokens,
            "dispatch_sequence": self.dispatch_sequence,
            "stage_sequence": self.stage_sequence,
            "diagnostic_sequence_id": self.diagnostic_sequence_id,
            "lm_losses": self.lm_losses,
            "aux_losses": self.aux_losses,
        }


def compare_equivalence_records(
    disabled: dict[str, Any],
    enabled: dict[str, Any],
    *,
    atol: float = 1e-6,
    rtol: float = 1e-6,
) -> dict[str, Any]:
    """Fail closed unless two frozen-forward records contain equal ordered values."""

    required_values = {
        "input_ids",
        "labels",
        "position_ids",
        "cu_seqlens",
        "actual_dispatch_token_indices",
        "actual_topk_indices",
        "actual_topk_gains",
        "actual_assignment_counts",
        "probe_identities",
        "output_probe",
    }
    required_global = {
        "schema_version",
        "mode",
        "world_size",
        "ranks",
        "validation_summary",
        "checkpoint_inventory_before",
        "checkpoint_inventory_after",
    }
    required_rank = {
        "rank",
        "mode",
        "values",
        "dispatch_calls",
        "dispatch_tokens",
        "lm_losses",
        "aux_losses",
        "output_probe_path",
        "output_probe_inventory",
    }

    for expected_mode, record in (("disabled", disabled), ("enabled", enabled)):
        missing_global = required_global.difference(record)
        if missing_global:
            raise ValueError(
                f"{expected_mode} equivalence record missing fields: {sorted(missing_global)}"
            )
        if record["schema_version"] != 1:
            raise ValueError(f"{expected_mode} equivalence schema is unsupported")
        if record["mode"] != expected_mode:
            raise ValueError(f"{expected_mode} equivalence mode identity is invalid")
        if not isinstance(record["world_size"], int) or record["world_size"] <= 0:
            raise ValueError(f"{expected_mode} world_size must be positive")
        if not isinstance(record["ranks"], list) or len(record["ranks"]) != record[
            "world_size"
        ]:
            raise ValueError(f"{expected_mode} world_size does not match rank records")
        observed_ranks = [rank.get("rank") for rank in record["ranks"]]
        if observed_ranks != list(range(record["world_size"])):
            raise ValueError(f"{expected_mode} rank membership is not ordered and complete")
        for rank in record["ranks"]:
            missing_rank = required_rank.difference(rank)
            if missing_rank:
                raise ValueError(
                    f"{expected_mode} rank record missing fields: {sorted(missing_rank)}"
                )
            if rank["mode"] != expected_mode:
                raise ValueError(f"{expected_mode} rank mode identity is invalid")
            if set(rank["values"]) != required_values:
                raise ValueError(f"{expected_mode} rank value schema is incomplete")
            if rank["dispatch_calls"] <= 0 or rank["dispatch_tokens"] <= 0:
                raise ValueError(f"{expected_mode} rank dispatch evidence is empty")
            if not rank["lm_losses"]:
                raise ValueError(f"{expected_mode} rank LM loss evidence is empty")
            output_probe_path = Path(rank["output_probe_path"])
            if not output_probe_path.is_file() or _file_inventory(output_probe_path) != rank[
                "output_probe_inventory"
            ]:
                raise ValueError(f"{expected_mode} output_probe artifact changed")
            torch.load(output_probe_path, map_location="cpu", weights_only=True)
        summary = record["validation_summary"]
        if not isinstance(summary, dict) or not {
            "val/lm_loss",
            "val/aux_loss",
        }.issubset(summary):
            raise ValueError(f"{expected_mode} validation summary is missing loss fields")
        if record.get("checkpoint_inventory_before") != record.get(
            "checkpoint_inventory_after"
        ):
            raise ValueError(f"{expected_mode} checkpoint inventory changed")
        if not record["checkpoint_inventory_before"].get("complete", False):
            raise ValueError(f"{expected_mode} checkpoint inventory is incomplete")
    for field in (
        "schema_version",
        "world_size",
        "checkpoint_inventory_before",
        "checkpoint_inventory_after",
    ):
        if disabled.get(field) != enabled.get(field):
            raise ValueError(f"equivalence field differs: {field}")
    disabled_ranks = disabled.get("ranks", [])
    enabled_ranks = enabled.get("ranks", [])
    if len(disabled_ranks) != len(enabled_ranks):
        raise ValueError("equivalence rank count differs")
    for disabled_rank, enabled_rank in zip(disabled_ranks, enabled_ranks, strict=True):
        for field in ("rank", "dispatch_calls", "dispatch_tokens"):
            if disabled_rank.get(field) != enabled_rank.get(field):
                raise ValueError(f"equivalence rank field differs: {field}")
        if disabled_rank.get("values") != enabled_rank.get("values"):
            raise ValueError("equivalence ordered values differ")
        disabled_output = torch.load(
            disabled_rank["output_probe_path"], map_location="cpu", weights_only=True
        )
        enabled_output = torch.load(
            enabled_rank["output_probe_path"], map_location="cpu", weights_only=True
        )
        try:
            torch.testing.assert_close(disabled_output, enabled_output, rtol=rtol, atol=atol)
        except AssertionError as error:
            raise ValueError("equivalence output_probe differs") from error
        for field in ("lm_losses", "aux_losses"):
            left = disabled_rank.get(field, [])
            right = enabled_rank.get(field, [])
            if len(left) != len(right) or any(
                not math.isclose(float(a), float(b), rel_tol=rtol, abs_tol=atol)
                for a, b in zip(left, right, strict=True)
            ):
                raise ValueError(f"equivalence floating field differs: {field}")
    for field in ("val/lm_loss", "val/aux_loss"):
        left = disabled.get("validation_summary", {}).get(field)
        right = enabled.get("validation_summary", {}).get(field)
        if left is None or right is None or not math.isclose(
            float(left), float(right), rel_tol=rtol, abs_tol=atol
        ):
            raise ValueError(f"equivalence validation field differs: {field}")
    return {"status": "PASS", "atol": atol, "rtol": rtol}


def finalize_persisted_equivalence(
    disabled_path: str | Path,
    enabled_path: str | Path,
    output_path: str | Path,
) -> dict[str, Any]:
    disabled_source = Path(disabled_path)
    enabled_source = Path(enabled_path)
    disabled = json.loads(disabled_source.read_text(encoding="utf-8"))
    enabled = json.loads(enabled_source.read_text(encoding="utf-8"))
    result = {
        "schema_version": 1,
        **compare_equivalence_records(disabled, enabled),
        "disabled_path": str(disabled_source),
        "disabled_inventory": _file_inventory(disabled_source),
        "enabled_path": str(enabled_source),
        "enabled_inventory": _file_inventory(enabled_source),
    }
    write_json_artifact_atomic(output_path, result)
    return result


_SAME_METHOD_RUNTIME_METRIC_NAMES = frozenset(
    {
        "validation_metrics/val/wall_time_sec",
        "validation_metrics/val/throughput_targets_per_sec",
        "runtime_resources/peak_memory_allocated_bytes_max",
        "runtime_resources/peak_memory_reserved_bytes_max",
        "runtime_resources/wall_time_sec",
        "runtime_resources/throughput_targets_per_sec",
        "window_artifact/size_bytes",
        "window_artifact/max_in_memory_completed_window_rows",
    }
)
_SAME_METHOD_RUNTIME_METRIC_PREFIXES = (
    "runtime_resources/per_rank/",
    "runtime_resources_rank/",
)
_SAME_METHOD_RUN_MANIFEST_FIELDS = frozenset(
    {"display_name", "service_run_id", "artifact_files", "global_artifact_path"}
)


def _is_same_method_runtime_metric(metric_name: str) -> bool:
    return metric_name in _SAME_METHOD_RUNTIME_METRIC_NAMES or metric_name.startswith(
        _SAME_METHOD_RUNTIME_METRIC_PREFIXES
    )


def _measure_numeric_difference(
    left: Any, right: Any, *, dtype: str
) -> dict[str, Any] | None:
    declared_dtype = getattr(torch, dtype)
    left_tensor = torch.as_tensor(left, dtype=declared_dtype)
    right_tensor = torch.as_tensor(right, dtype=declared_dtype)
    if left_tensor.shape != right_tensor.shape:
        return {
            "shape_left": list(left_tensor.shape),
            "shape_right": list(right_tensor.shape),
        }
    unequal = left_tensor != right_tensor
    differing_elements = int(unequal.sum().item())
    if differing_elements == 0:
        return None
    common_dtype = (
        torch.complex128
        if left_tensor.is_complex() or right_tensor.is_complex()
        else torch.float64
    )
    absolute = torch.abs(
        left_tensor.to(common_dtype) - right_tensor.to(common_dtype)
    )
    return {
        "differing_elements": differing_elements,
        "max_abs_difference": float(absolute.max().item()),
    }


def _load_validated_numeric_artifact(
    path: Path,
    *,
    evaluator_identity: Mapping[str, Any],
    checkpoint_identity: str,
    data_identity: Mapping[str, Any],
) -> dict[str, Any]:
    artifact = json.loads(path.read_text(encoding="utf-8"))
    if set(artifact) != {"schema_version", "numeric_records", "descriptive_metadata"}:
        raise ValueError(f"numeric artifact envelope is not exact: {path}")
    if artifact["schema_version"] != NUMERIC_ARTIFACT_SCHEMA_VERSION:
        raise ValueError(f"numeric artifact schema is unsupported: {path}")
    records = artifact["numeric_records"]
    metadata = artifact["descriptive_metadata"]
    if not isinstance(records, list) or not isinstance(metadata, dict):
        raise ValueError(f"numeric artifact payload types are invalid: {path}")
    names: list[str] = []
    for record in records:
        if not isinstance(record, dict):
            raise ValueError(f"numeric artifact record is not a mapping: {path}")
        validate_numeric_record(record)
        if record["evaluator_identity"] != evaluator_identity:
            raise ValueError(f"numeric artifact evaluator identity is inconsistent: {path}")
        if record["checkpoint_identity"] != checkpoint_identity:
            raise ValueError(f"numeric artifact checkpoint identity is inconsistent: {path}")
        if record["data_identity"] != data_identity:
            raise ValueError(f"numeric artifact data identity is inconsistent: {path}")
        names.append(str(record["metric_name"]))
    if len(names) != len(set(names)):
        raise ValueError(f"numeric artifact metric names are duplicated: {path}")
    return artifact


def _validated_manifest_artifacts(
    manifest_path: Path,
    manifest: Mapping[str, Any],
) -> dict[str, Path]:
    required = {
        "schema_version",
        "method",
        "display_name",
        "service_run_id",
        "job_type",
        "checkpoint",
        "dataset",
        "tokenizer",
        "probe",
        "environment",
        "comparison_contract",
        "comparison_validation",
        "applicability",
        "artifact_files",
        "global_artifact_path",
    }
    if set(manifest) != required or manifest["schema_version"] != 1:
        raise ValueError(f"same-method manifest envelope is not exact: {manifest_path}")
    if suite_job_role(str(manifest["job_type"])) != "validation-smoke":
        raise ValueError("same-method acceleration comparison requires validation-smoke")
    checkpoint = manifest["checkpoint"]
    if (
        not isinstance(checkpoint, Mapping)
        or checkpoint.get("read_only") is not True
        or checkpoint.get("inventory_before") != checkpoint.get("inventory_after")
    ):
        raise ValueError(f"same-method checkpoint inventory is not immutable: {manifest_path}")
    environment = manifest["environment"]
    world_size = int(environment.get("world_size", 0))
    if world_size <= 0:
        raise ValueError(f"same-method manifest world size is invalid: {manifest_path}")
    expected_names = {
        "dispatch-global.json",
        "window-counts.sqlite3",
        *(f"dispatch-rank-{rank:02d}.json" for rank in range(world_size)),
    }
    inventories = manifest["artifact_files"]
    if not isinstance(inventories, Mapping) or set(inventories) != expected_names:
        raise ValueError(f"same-method artifact membership is not exact: {manifest_path}")
    paths: dict[str, Path] = {}
    for name in sorted(expected_names):
        inventory = inventories[name]
        if not isinstance(inventory, Mapping):
            raise ValueError(f"same-method artifact inventory is invalid: {name}")
        path = Path(str(inventory.get("path", ""))).resolve()
        if path.name != name or _file_inventory(path) != dict(inventory):
            raise ValueError(f"same-method artifact inventory changed: {name}")
        paths[name] = path
    if str(paths["dispatch-global.json"]) != str(
        Path(str(manifest["global_artifact_path"])).resolve()
    ):
        raise ValueError("same-method global artifact path differs from its inventory")
    contract = manifest["comparison_contract"]
    if not isinstance(contract, Mapping) or set(contract) != set(COMPARISON_FIELDS):
        raise ValueError(f"same-method comparison contract is incomplete: {manifest_path}")
    expected_schema = {
        "schema_version": NUMERIC_ARTIFACT_SCHEMA_VERSION,
        "required_numeric_record_fields": sorted(REQUIRED_NUMERIC_RECORD_FIELDS),
        "metric_axes_schema": [
            {"path_pattern": pattern, "axes": list(axes)}
            for pattern, axes in NUMERIC_METRIC_AXES_SCHEMA
        ],
    }
    dataset = manifest["dataset"]
    tokenizer = manifest["tokenizer"]
    probe = manifest["probe"]
    environment = manifest["environment"]
    observed_probe = probe.get("observed_layer_sample_identities", {})
    observed_identity_lists = list(observed_probe.values())
    if (
        contract["schema_identity"] != expected_schema
        or contract["reduction_identity"] != EXACT_GLOBAL_REDUCTION_IDENTITY
        or contract["dataset_manifest_path"] != dataset.get("manifest")
        or contract["dataset_manifest_files"] != dataset.get("manifest_files")
        or contract["tokenizer_path"] != tokenizer.get("path")
        or contract["tokenizer_configuration"] != tokenizer.get("configuration")
        or contract["population_identity"]
        != {
            "dataset_root": dataset.get("root"),
            "shifted_targets": dataset.get("actual_shifted_targets"),
        }
        or not observed_identity_lists
        or any(values != observed_identity_lists[0] for values in observed_identity_lists)
        or contract["probe_identities"] != observed_identity_lists[0]
        or int(probe.get("tokens", -1)) != len(observed_identity_lists[0])
        or contract["hardware_class"] != environment.get("hardware_class")
        or contract["runtime_compatibility"] != environment.get("compatibility")
    ):
        raise ValueError(f"same-method manifest mirrors are inconsistent: {manifest_path}")
    return paths


def _compare_numeric_artifact_pair(
    *,
    name: str,
    reference_path: Path,
    candidate_path: Path,
    reference_evaluator: Mapping[str, Any],
    candidate_evaluator: Mapping[str, Any],
    reference_checkpoint: str,
    candidate_checkpoint: str,
    reference_data: Mapping[str, Any],
    candidate_data: Mapping[str, Any],
    semantic_differences: list[dict[str, Any]],
    runtime_differences: list[dict[str, Any]],
    provenance_differences: list[dict[str, Any]],
) -> int:
    reference = _load_validated_numeric_artifact(
        reference_path,
        evaluator_identity=reference_evaluator,
        checkpoint_identity=reference_checkpoint,
        data_identity=reference_data,
    )
    candidate = _load_validated_numeric_artifact(
        candidate_path,
        evaluator_identity=candidate_evaluator,
        checkpoint_identity=candidate_checkpoint,
        data_identity=candidate_data,
    )
    if set(reference["descriptive_metadata"]) != set(candidate["descriptive_metadata"]):
        semantic_differences.append(
            {"artifact": name, "field": "descriptive_metadata_keys"}
        )
    else:
        for field in sorted(reference["descriptive_metadata"]):
            if reference["descriptive_metadata"][field] == candidate[
                "descriptive_metadata"
            ][field]:
                continue
            difference = {"artifact": name, "field": f"descriptive_metadata/{field}"}
            if name == "dispatch-global.json" and field == "window_artifact/path":
                provenance_differences.append(difference)
            else:
                semantic_differences.append(difference)
    reference_records = reference["numeric_records"]
    candidate_records = candidate["numeric_records"]
    reference_names = [record["metric_name"] for record in reference_records]
    candidate_names = [record["metric_name"] for record in candidate_records]
    if reference_names != candidate_names:
        semantic_differences.append(
            {
                "artifact": name,
                "field": "ordered_metric_names",
                "reference_count": len(reference_names),
                "candidate_count": len(candidate_names),
            }
        )
        return len(reference_records)
    for reference_record, candidate_record in zip(
        reference_records, candidate_records, strict=True
    ):
        metric_name = str(reference_record["metric_name"])
        if set(reference_record) != set(candidate_record):
            semantic_differences.append(
                {"artifact": name, "metric_name": metric_name, "field": "record_keys"}
            )
            continue
        for field in sorted(reference_record):
            if field in {"data", "evaluator_identity"}:
                continue
            if reference_record[field] != candidate_record[field]:
                semantic_differences.append(
                    {"artifact": name, "metric_name": metric_name, "field": field}
                )
        numeric_difference = _measure_numeric_difference(
            reference_record["data"],
            candidate_record["data"],
            dtype=str(reference_record["dtype"]),
        )
        if numeric_difference is None:
            continue
        difference = {
            "artifact": name,
            "metric_name": metric_name,
            **numeric_difference,
        }
        if _is_same_method_runtime_metric(metric_name):
            runtime_differences.append(difference)
        else:
            semantic_differences.append(difference)
    return len(reference_records)


def _quote_sqlite_identifier(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def _compare_window_artifacts(
    reference_path: Path,
    candidate_path: Path,
    semantic_differences: list[dict[str, Any]],
) -> dict[str, int]:
    connections = [sqlite3.connect(path) for path in (reference_path, candidate_path)]
    try:
        for path, connection in zip(
            (reference_path, candidate_path), connections, strict=True
        ):
            if connection.execute("PRAGMA integrity_check").fetchone() != ("ok",):
                raise ValueError(f"window artifact integrity check failed: {path}")
        table_names = []
        for connection in connections:
            table_names.append(
                [
                    str(name)
                    for (name,) in connection.execute(
                        "SELECT name FROM sqlite_master "
                        "WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
                    )
                ]
            )
        if table_names[0] != table_names[1]:
            semantic_differences.append(
                {"artifact": "window-counts.sqlite3", "field": "sqlite_tables"}
            )
            return {}
        row_counts: dict[str, int] = {}
        for table in table_names[0]:
            quoted = _quote_sqlite_identifier(table)
            table_info = [
                tuple(row)
                for row in connections[0].execute(f"PRAGMA table_info({quoted})")
            ]
            candidate_info = [
                tuple(row)
                for row in connections[1].execute(f"PRAGMA table_info({quoted})")
            ]
            if table_info != candidate_info:
                semantic_differences.append(
                    {
                        "artifact": "window-counts.sqlite3",
                        "table": table,
                        "field": "table_info",
                    }
                )
                continue
            index_lists = [
                [tuple(row) for row in connection.execute(f"PRAGMA index_list({quoted})")]
                for connection in connections
            ]
            if index_lists[0] != index_lists[1]:
                semantic_differences.append(
                    {
                        "artifact": "window-counts.sqlite3",
                        "table": table,
                        "field": "index_list",
                    }
                )
                continue
            index_mismatch = False
            for index_row in index_lists[0]:
                index_name = _quote_sqlite_identifier(str(index_row[1]))
                index_info = [
                    [
                        tuple(row)
                        for row in connection.execute(f"PRAGMA index_info({index_name})")
                    ]
                    for connection in connections
                ]
                if index_info[0] != index_info[1]:
                    semantic_differences.append(
                        {
                            "artifact": "window-counts.sqlite3",
                            "table": table,
                            "index": str(index_row[1]),
                            "field": "index_info",
                        }
                    )
                    index_mismatch = True
            if index_mismatch:
                continue
            columns = [str(row[1]) for row in table_info]
            primary = [
                str(row[1])
                for row in sorted(table_info, key=lambda row: int(row[5]))
                if int(row[5]) > 0
            ]
            order = primary or columns
            query = f"SELECT * FROM {quoted} ORDER BY " + ", ".join(
                _quote_sqlite_identifier(column) for column in order
            )
            cursors = [connection.execute(query) for connection in connections]
            differing_rows = 0
            numeric_by_column: dict[str, dict[str, float | int]] = {}
            row_count = 0
            while True:
                rows = [cursor.fetchone() for cursor in cursors]
                if rows == [None, None]:
                    break
                row_count += 1
                if None in rows:
                    differing_rows += 1
                    continue
                if rows[0] == rows[1]:
                    continue
                differing_rows += 1
                for column, left, right in zip(columns, rows[0], rows[1], strict=True):
                    if left == right or not isinstance(left, (int, float)) or not isinstance(
                        right, (int, float)
                    ):
                        continue
                    measured = numeric_by_column.setdefault(
                        column, {"differing_elements": 0, "max_abs_difference": 0.0}
                    )
                    measured["differing_elements"] = int(
                        measured["differing_elements"]
                    ) + 1
                    measured["max_abs_difference"] = max(
                        float(measured["max_abs_difference"]), abs(float(left) - float(right))
                    )
            row_counts[table] = row_count
            if differing_rows:
                semantic_differences.append(
                    {
                        "artifact": "window-counts.sqlite3",
                        "table": table,
                        "differing_rows": differing_rows,
                        "numeric_differences": numeric_by_column,
                    }
                )
        return row_counts
    finally:
        for connection in connections:
            connection.close()


def compare_persisted_same_method_acceleration(
    reference_manifest_path: str | Path,
    candidate_manifest_path: str | Path,
) -> dict[str, Any]:
    """Compare two complete metrics-enabled runs without changing either schema owner."""
    manifest_paths = [
        Path(reference_manifest_path).resolve(),
        Path(candidate_manifest_path).resolve(),
    ]
    manifests = [
        json.loads(path.read_text(encoding="utf-8")) for path in manifest_paths
    ]
    artifact_paths = [
        _validated_manifest_artifacts(path, manifest)
        for path, manifest in zip(manifest_paths, manifests, strict=True)
    ]
    reference, candidate = manifests
    semantic_differences: list[dict[str, Any]] = []
    runtime_differences: list[dict[str, Any]] = []
    provenance_differences: list[dict[str, Any]] = []
    if set(reference) != set(candidate):
        semantic_differences.append({"field": "manifest_keys"})
    for field in sorted(set(reference) & set(candidate)):
        if field in _SAME_METHOD_RUN_MANIFEST_FIELDS or field == "comparison_contract":
            if reference[field] != candidate[field]:
                provenance_differences.append({"field": field})
            continue
        if reference[field] != candidate[field]:
            semantic_differences.append({"field": field})
    reference_contract = reference["comparison_contract"]
    candidate_contract = candidate["comparison_contract"]
    for field in COMPARISON_FIELDS:
        if field == "evaluator_identity":
            continue
        if reference_contract[field] != candidate_contract[field]:
            semantic_differences.append(
                {"field": f"comparison_contract/{field}"}
            )
    for field in ("display_name", "service_run_id", "global_artifact_path"):
        if reference[field] == candidate[field]:
            raise ValueError(f"same-method comparison requires fresh run identity: {field}")
    numeric_record_counts: dict[str, int] = {}
    reference_data_identity = {
        "manifest_path": reference["dataset"]["manifest"],
        "files": reference["dataset"]["manifest_files"],
    }
    candidate_data_identity = {
        "manifest_path": candidate["dataset"]["manifest"],
        "files": candidate["dataset"]["manifest_files"],
    }
    for name in sorted(set(artifact_paths[0]) - {"window-counts.sqlite3"}):
        numeric_record_counts[name] = _compare_numeric_artifact_pair(
            name=name,
            reference_path=artifact_paths[0][name],
            candidate_path=artifact_paths[1][name],
            reference_evaluator=reference_contract["evaluator_identity"],
            candidate_evaluator=candidate_contract["evaluator_identity"],
            reference_checkpoint=reference["checkpoint"]["path"],
            candidate_checkpoint=candidate["checkpoint"]["path"],
            reference_data=reference_data_identity,
            candidate_data=candidate_data_identity,
            semantic_differences=semantic_differences,
            runtime_differences=runtime_differences,
            provenance_differences=provenance_differences,
        )
    sqlite_rows = _compare_window_artifacts(
        artifact_paths[0]["window-counts.sqlite3"],
        artifact_paths[1]["window-counts.sqlite3"],
        semantic_differences,
    )
    if semantic_differences:
        raise ValueError(
            "same-method semantic comparison failed: "
            + json.dumps(semantic_differences, sort_keys=True, allow_nan=False)
        )
    return {
        "schema_version": 1,
        "status": "PASS",
        "method": reference["method"],
        "job_type": reference["job_type"],
        "reference_manifest": str(manifest_paths[0]),
        "candidate_manifest": str(manifest_paths[1]),
        "artifact_names": sorted(artifact_paths[0]),
        "numeric_record_counts": numeric_record_counts,
        "sqlite_row_counts": sqlite_rows,
        "semantic_numeric_comparison": "exact",
        "tolerance_applied": False,
        "runtime_numeric_differences": runtime_differences,
        "provenance_differences": provenance_differences,
    }


def finalize_persisted_same_method_acceleration(
    reference_manifest_path: str | Path,
    candidate_manifest_path: str | Path,
    output_path: str | Path,
) -> dict[str, Any]:
    result = compare_persisted_same_method_acceleration(
        reference_manifest_path, candidate_manifest_path
    )
    write_json_artifact_atomic(output_path, result)
    return result


def select_validation_summary(metrics: dict[str, Any]) -> dict[str, Any]:
    missing = [field for field in VALIDATION_SUMMARY_FIELDS if field not in metrics]
    if missing:
        raise RuntimeError(f"accepted validator summary is missing fields: {missing}")
    return {field: metrics[field] for field in VALIDATION_SUMMARY_FIELDS}


def _file_inventory(path: Path, *, relative_to: Path | None = None) -> dict[str, Any]:
    resolved = path.resolve()
    stat = resolved.stat()
    return {
        "path": str(resolved.relative_to(relative_to.resolve())) if relative_to else str(resolved),
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def _tree_inventory(path: Path) -> list[dict[str, Any]]:
    resolved = path.resolve()
    if resolved.is_file():
        return [_file_inventory(resolved)]
    if not resolved.is_dir():
        raise FileNotFoundError(resolved)
    files = sorted(item for item in resolved.rglob("*") if item.is_file())
    if not files:
        raise ValueError(f"identity tree is empty: {resolved}")
    return [_file_inventory(item, relative_to=resolved) for item in files]


def _write_tensor_artifact_atomic(path: Path, tensor: torch.Tensor) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            torch.save(tensor.detach().to("cpu", torch.float32), handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    stored = torch.load(path, map_location="cpu", weights_only=True)
    torch.testing.assert_close(stored, tensor.detach().to("cpu", torch.float32), rtol=0, atol=0)
    return _file_inventory(path)


def checkpoint_preflight_inventory(path: Path) -> dict[str, Any]:
    checkpoint = Path(path)
    complete = validate_checkpoint_complete(checkpoint)
    files = []
    if checkpoint.is_dir():
        for item in sorted(candidate for candidate in checkpoint.rglob("*") if candidate.is_file()):
            stat = item.stat()
            files.append(
                {
                    "path": str(item.relative_to(checkpoint)),
                    "size_bytes": stat.st_size,
                    "mtime_ns": stat.st_mtime_ns,
                }
            )
    return {"complete": complete, "files": files}


def _evaluator_identity() -> dict[str, Any]:
    root = Path(__file__).resolve().parents[1]
    paths = tuple(root / relative for relative in WORKFLOW_EVALUATOR_RELATIVE_PATHS)
    return {"files": [_file_inventory(path) for path in paths]}


def _json_normalized(value: Mapping[str, Any]) -> dict[str, Any]:
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))


def persist_full_validation_stage(config: Any) -> str:
    """Persist one validated rank input after the process group is gone."""
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        raise RuntimeError("full validation stage persistence requires no process group")
    pending = getattr(config, "_checkpoint_metric_full_stage", None)
    if not isinstance(pending, Mapping):
        raise RuntimeError("full validation produced no pending rank stage")
    rank = int(pending["rank"])
    local_artifact = dict(pending["local_artifact"])
    store = dict(local_artifact.get("population_store") or {})
    if store.get("backend") != "sqlite3":
        raise RuntimeError("full validation rank stage has no SQLite population store")
    store_path = Path(str(store.get("path", ""))).resolve()
    store.update(
        {
            "path": str(store_path),
            "rank": rank,
            "lifecycle": "closed_retained_for_single_process_finalizer",
            "inventory": _file_inventory(store_path),
        }
    )
    local_artifact["population_store"] = store
    output_root = Path(str(pending["output_root"])).resolve()
    manifest_path = Path(str(pending["manifest_path"])).resolve()
    manifest_files = [
        line.strip()
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    tokenizer_path = Path(str(pending["tokenizer_path"])).resolve()
    checkpoint_path = Path(str(pending["checkpoint_path"])).resolve()
    post_process_metadata = {
        "output_root": str(output_root),
        "manifest_path": str(manifest_path),
        "manifest_files": manifest_files,
        "tokenizer_path": str(tokenizer_path),
        "tokenizer_configuration": {"files": _tree_inventory(tokenizer_path)},
        "checkpoint_path": str(checkpoint_path),
        "evaluator_identity": _evaluator_identity(),
        "runtime_provenance": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "gpu_names": [
                torch.cuda.get_device_name(index)
                for index in range(torch.cuda.device_count())
            ],
            "world_size": int(pending["world_size"]),
            "per_gpu_batch_size": int(config.validation.batch_size),
        },
        "job_config": config.to_dict(),
    }
    processor = getattr(config, "_checkpoint_metric_processor", None)
    logger = getattr(processor, "logger", None)
    wandb_records = (
        list(logger.records)
        if isinstance(logger, DeferredSuiteValidationLogger)
        else []
    )
    if rank == 0 and (not logger.closed or len(wandb_records) != 1):
        raise RuntimeError("rank zero did not close one complete deferred metric record")
    record = _json_normalized(
        {
            **{key: value for key, value in pending.items() if key != "local_artifact"},
            **post_process_metadata,
            "local_artifact": local_artifact,
            "wandb_records": wandb_records,
        }
    )
    stage_dir = (
        Path(record["output_root"])
        / record["display_name"]
        / "finalization-stage"
    )
    stage_dir.mkdir(parents=True, exist_ok=True)
    stage_path = stage_dir / f"rank-{rank:02d}.json"
    return write_json_artifact_atomic(stage_path, record)


def validate_persisted_validation_stage_commonality(
    rank_records: Sequence[Mapping[str, Any]],
) -> None:
    """Validate only fields that semantically must agree across ranks."""
    if not rank_records:
        raise ValueError("persisted full finalizer has no rank stages")
    rank_zero = rank_records[0]
    for rank, record in enumerate(rank_records):
        if int(record.get("rank", -1)) != rank:
            raise ValueError("persisted full finalizer rank membership is not ordered")
        for field in PERSISTED_STAGE_COMMON_FIELDS:
            if record.get(field) != rank_zero.get(field):
                raise ValueError(f"persisted full rank stages differ for {field}")
        missing_semantic_fields = set(GLOBAL_VALIDATION_SEMANTIC_FIELDS) - set(
            record["validation_summary"]
        )
        if missing_semantic_fields:
            raise ValueError(
                "persisted full rank stage lacks globally reduced validation fields: "
                f"{sorted(missing_semantic_fields)}"
            )
        for field in GLOBAL_VALIDATION_SEMANTIC_FIELDS:
            if record["validation_summary"].get(field) != rank_zero[
                "validation_summary"
            ].get(field):
                raise ValueError(
                    "persisted full rank stages differ for globally reduced "
                    f"validation field {field}"
                )
        local_wall_time = float(record["rank_local_wall_time_sec"])
        if local_wall_time <= 0 or record["validation_summary"].get(
            "val/wall_time_sec"
        ) != local_wall_time:
            raise ValueError("persisted full rank stage wall time is internally invalid")
        if record["validation_summary"].get(
            "val/throughput_targets_per_sec"
        ) != int(record["target_count"]) / local_wall_time:
            raise ValueError("persisted full rank stage throughput is internally invalid")


def finalize_persisted_validation_run(stage_directory: str | Path) -> dict[str, Any]:
    """Finalize one full run after every distributed worker has exited."""
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        raise RuntimeError("persisted full finalizer must not have a process group")
    stage_dir = Path(stage_directory).resolve()
    rank_zero_path = stage_dir / "rank-00.json"
    rank_zero = json.loads(rank_zero_path.read_text(encoding="utf-8"))
    service_run_id = os.environ["WANDB_RUN_ID"]
    world_size = int(rank_zero["world_size"])
    if world_size <= 0:
        raise ValueError("persisted full finalizer requires a positive world size")
    rank_paths = [stage_dir / f"rank-{rank:02d}.json" for rank in range(world_size)]
    observed_stage_files = sorted(
        path.name for path in stage_dir.iterdir() if path.is_file() and path.name != "request.json"
    )
    if observed_stage_files != [path.name for path in rank_paths]:
        raise ValueError("persisted full finalizer rank stage set is not exact and ordered")
    rank_records = [json.loads(path.read_text(encoding="utf-8")) for path in rank_paths]
    validate_persisted_validation_stage_commonality(rank_records)
    rank_artifacts: list[dict[str, Any]] = []
    store_inventories: list[dict[str, Any]] = []
    for rank, record in enumerate(rank_records):
        artifact = dict(record["local_artifact"])
        if artifact.get("validation_status") != _VALIDATED_LOCAL:
            raise ValueError("persisted local artifact lacks completed deep validation")
        if int(artifact.get("rank", -1)) != rank or int(
            artifact.get("world_size", -1)
        ) != world_size:
            raise ValueError("persisted local artifact rank identity is invalid")
        store = artifact["population_store"]
        if int(store.get("rank", -1)) != rank:
            raise ValueError("persisted population store rank identity is invalid")
        inventory = _file_inventory(Path(store["path"]))
        if inventory != store.get("inventory"):
            raise ValueError("persisted population store changed before finalization")
        store_inventories.append(inventory)
        rank_artifacts.append(artifact)
    request = _json_normalized(
        {
            "schema_version": 1,
            "status": "READY_FOR_SINGLE_PROCESS_FINALIZATION",
            "method": rank_zero["method"],
            "display_name": rank_zero["display_name"],
            "service_run_id": service_run_id,
            "rank_files": [_file_inventory(path) for path in rank_paths],
            "population_stores": store_inventories,
        }
    )
    request_path = stage_dir / "request.json"
    write_json_artifact_atomic(request_path, request)
    output_root = Path(rank_zero["output_root"])
    output_dir = output_root / rank_zero["display_name"]
    window_path = output_dir / "window-counts.sqlite3"
    merged = merge_rank_artifacts(
        rank_artifacts,
        window_tokens=rank_zero["window_tokens"],
        bad_window_mard_thresholds=rank_zero["bad_window_mard_thresholds"],
        lexical_min_token_count=int(rank_zero["lexical_min_token_count"]),
        window_artifact_path=window_path,
    )
    expected_layers = list(map(str, rank_zero["expected_layers"]))
    # Rank zero owns final elapsed time and throughput; other ranks retain their
    # independently measured wall times only as rank-local runtime evidence.
    validation_summary = dict(rank_zero["validation_summary"])
    merged["canonical_layers"] = expected_layers
    merged["rank_count"] = world_size
    merged["validation_metrics"] = validation_summary
    merged["applicability"] = applicability_ledger()
    rank_resources = [artifact["runtime_resources_rank"] for artifact in rank_artifacts]
    target_count = int(rank_zero["target_count"])
    wall_time = float(rank_zero["rank_local_wall_time_sec"])
    final_throughput_targets_per_sec = target_count / wall_time
    validation_summary["val/wall_time_sec"] = wall_time
    validation_summary[
        "val/throughput_targets_per_sec"
    ] = final_throughput_targets_per_sec
    merged["runtime_resources"] = {
        "per_rank": rank_resources,
        "peak_memory_allocated_bytes_max": max(
            int(record["peak_memory_allocated_bytes"]) for record in rank_resources
        ),
        "peak_memory_reserved_bytes_max": max(
            int(record["peak_memory_reserved_bytes"]) for record in rank_resources
        ),
        "wall_time_sec": wall_time,
        "shifted_targets": target_count,
        "throughput_targets_per_sec": final_throughput_targets_per_sec,
    }
    global_artifact = validate_global_artifact_envelope(
        artifact=merged,
        expected_layers=expected_layers,
        expected_rank_count=world_size,
        rank_artifacts=rank_artifacts,
        expected_probe_count=int(rank_zero["probe_tokens"]),
        top_k=int(rank_zero["top_k"]),
        required_controls=rank_zero["required_controls"],
    )
    headlines = project_suite_headlines(global_artifact)
    manifest_path = Path(rank_zero["manifest_path"])
    manifest_files = list(map(str, rank_zero["manifest_files"]))
    data_identity = {
        "manifest_path": str(manifest_path.resolve()),
        "files": manifest_files,
    }
    checkpoint_path = Path(rank_zero["checkpoint_path"])
    evaluator_identity = dict(rank_zero["evaluator_identity"])
    for artifact in rank_artifacts:
        serialized_artifact = dict(artifact)
        serialized_artifact.pop("output_similarity_level2_global_per_layer", None)
        serialized_artifact["population_store"] = {
            "backend": "sqlite3",
            "lifecycle": "retained_finalization_source",
        }
        local_target_count = next(
            iter(artifact.get("routed_tokens_per_layer", {}).values()), 0
        )
        encoded = serialize_numeric_artifact(
            serialized_artifact,
            population_type="rank_local_full",
            population_identity=(
                f"{load_suite_contract()['dataset_root']}:rank={artifact['rank']}:"
                f"targets={local_target_count}"
            ),
            data_identity=data_identity,
            checkpoint_identity=str(checkpoint_path),
            evaluator_identity=evaluator_identity,
        )
        write_json_artifact_atomic(
            output_dir / f"dispatch-rank-{int(artifact['rank']):02d}.json", encoded
        )
    encoded_global = serialize_numeric_artifact(
        global_artifact,
        population_type="full",
        population_identity=f"{load_suite_contract()['dataset_root']}:{target_count}",
        data_identity=data_identity,
        checkpoint_identity=str(checkpoint_path),
        evaluator_identity=evaluator_identity,
    )
    global_record = write_json_artifact_atomic(
        output_dir / "dispatch-global.json", encoded_global
    )
    checkpoint_inventory_before = rank_zero.get("checkpoint_inventory_before")
    checkpoint_inventory_after = checkpoint_preflight_inventory(checkpoint_path)
    if checkpoint_inventory_before != checkpoint_inventory_after:
        raise RuntimeError("checkpoint inventory changed during validation")
    dispatch_files = sorted(output_dir.glob("dispatch-*.json"))
    if len(dispatch_files) != world_size + 1:
        raise RuntimeError("rank/global artifact set is incomplete after finalization")
    if window_path.stat().st_size != int(global_artifact["window_artifact"]["size_bytes"]):
        raise RuntimeError("window artifact identity is incomplete or changed")
    file_inventory = {
        path.name: _file_inventory(path) for path in [*dispatch_files, window_path]
    }
    observed_probe_records = global_artifact[
        "output_similarity_sufficient_statistics_per_layer"
    ]
    if set(observed_probe_records) != set(expected_layers):
        raise RuntimeError("observed probe identities missed one or more layers")
    probe_identity = {
        "seed": load_suite_contract()["probe_seed"],
        "tokens": load_suite_contract()["probe_tokens"],
        "source_sequences": load_suite_contract()["probe_source_sequences"],
        "selection": "seeded_without_replacement_first_fixed_validation_sequences",
        "observed_layer_sample_identities": {
            layer: record["sample_identities"]
            for layer, record in sorted(observed_probe_records.items())
        },
    }
    probe_identities = next(
        iter(probe_identity["observed_layer_sample_identities"].values())
    )
    if any(
        identities != probe_identities
        for identities in probe_identity["observed_layer_sample_identities"].values()
    ):
        raise RuntimeError("observed probe identities differ across layers")
    runtime_provenance = dict(rank_zero["runtime_provenance"])
    comparison_contract, runtime_provenance = build_comparison_contract(
        dataset_manifest_path=str(manifest_path.resolve()),
        dataset_manifest_files=manifest_files,
        tokenizer_path=str(Path(rank_zero["tokenizer_path"]).resolve()),
        tokenizer_configuration=rank_zero["tokenizer_configuration"],
        seq_len=int(load_suite_contract()["seq_len"]),
        precision=str(load_suite_contract()["precision"]),
        population_identity={
            "dataset_root": load_suite_contract()["dataset_root"],
            "shifted_targets": target_count,
        },
        probe_identities=probe_identities,
        evaluator_identity=evaluator_identity,
        runtime_compatibility=load_suite_contract()["runtime_compatibility"],
        runtime_provenance=runtime_provenance,
    )
    metric_manifest = {
        "schema_version": 1,
        "method": rank_zero["method"],
        "display_name": rank_zero["display_name"],
        "service_run_id": service_run_id,
        "job_type": rank_zero["job_type"],
        "checkpoint": {
            "path": str(checkpoint_path),
            "metadata_inventory": _file_inventory(checkpoint_path / ".metadata"),
            "read_only": True,
            "inventory_before": checkpoint_inventory_before,
            "inventory_after": checkpoint_inventory_after,
        },
        "dataset": {
            "root": load_suite_contract()["dataset_root"],
            "manifest": str(manifest_path),
            "manifest_files": manifest_files,
            "actual_shifted_targets": target_count,
        },
        "tokenizer": {
            "path": rank_zero["tokenizer_path"],
            "configuration": rank_zero["tokenizer_configuration"],
        },
        "probe": probe_identity,
        "environment": runtime_provenance,
        "comparison_contract": comparison_contract,
        "comparison_validation": {
            "status": "PENDING_ALL_PERSISTED_MANIFESTS",
            "reason": (
                "cross-method equality is validated after "
                f"{WORKFLOW_METHOD_COUNT} independent full manifests exist"
            ),
        },
        "applicability": applicability_ledger(),
        "artifact_files": file_inventory,
        "global_artifact_path": global_record,
        "finalization_stage_request": _file_inventory(request_path),
    }
    write_json_artifact_atomic(output_dir / selected_manifest_basename(), metric_manifest)
    wandb_records = rank_zero.get("wandb_records", [])
    if len(wandb_records) != 1:
        raise RuntimeError("persisted finalizer requires one deferred historical metric record")
    logger = SuiteValidationWandBLogger("", rank_zero["job_config"])
    record = wandb_records[0]
    metrics = dict(record["metrics"])
    metrics.update(headlines)
    metrics[
        "val/throughput_targets_per_sec"
    ] = final_throughput_targets_per_sec
    metrics["val/checkpoint_metrics/dispatch_calls"] = int(
        global_artifact["dispatch_calls"]
    )
    logger.log(metrics, int(record["step"]))
    logger.close()
    return {
        "status": "PASS",
        "manifest_path": str(output_dir / selected_manifest_basename()),
        "global_artifact_path": global_record,
        "stage_request_path": str(request_path),
    }


def enforce_suite_contract(config: Any, method: str, contract: dict[str, Any]) -> None:
    if method not in contract["method_contracts"]:
        raise ValueError("method is absent from the canonical suite contract")
    expected_checkpoint = selected_checkpoint_path()
    if str(config.checkpoint.initial_load_path) != expected_checkpoint:
        raise ValueError("checkpoint does not match the method's canonical suite identity")
    if str(config.model.tokenizer_path) != contract["tokenizer_path"]:
        raise ValueError("tokenizer does not match the canonical suite contract")
    if str(config.training.mixed_precision_param) != contract["precision"]:
        raise ValueError("precision does not match the canonical suite contract")
    for owner in (config.training, config.validation):
        if str(owner.dataset) != contract["dataset_root"]:
            raise ValueError("dataset does not match the canonical suite contract")
        if int(owner.seq_len) != int(contract["seq_len"]):
            raise ValueError("sequence length does not match the canonical suite contract")
    if contract["training_manifest"] == contract["validation_manifest"]:
        raise ValueError("canonical training and validation manifests must be disjoint identities")
    if str(config.training.data_files) != contract["training_manifest"]:
        raise ValueError("training setup manifest does not match the canonical suite contract")
    if str(config.validation.data_files) != contract["validation_manifest"]:
        raise ValueError("validation manifest does not match the canonical suite contract")
    if int(config.validation.seed) != int(contract["validation_seed"]):
        raise ValueError("validation seed does not match the canonical suite contract")
    if int(config.training.batch_size) != int(config.validation.batch_size):
        raise ValueError("training and validation batch arguments must match")
    if int(config.validation.batch_size) <= 0:
        raise ValueError("common validation batch must be positive")
    if int(os.environ.get("WORLD_SIZE", "0")) <= 0:
        raise ValueError("runtime world size must be positive")
    metrics_mode = os.environ.get("FORMAL_V3_CHECKPOINT_METRICS_MODE", "enabled")
    if metrics_mode not in {"enabled", "disabled"}:
        raise ValueError("checkpoint metrics mode must be enabled or disabled")
    job_type = os.environ.get("WANDB_JOB_TYPE", "")
    job_role = suite_job_role(job_type)
    if job_role == "validation-full" and metrics_mode != "enabled":
        raise ValueError("full validation requires checkpoint metrics enabled")
    enforce_runtime_world_size(config, method, contract)
    if job_role == "validation-smoke" and int(config.validation.tokens) <= 0:
        raise ValueError("smoke validation requires a positive fixed token budget")


def enforce_runtime_world_size(config: Any, method: str, contract: Mapping[str, Any]) -> None:
    del config
    if method not in contract.get("method_contracts", {}):
        raise ValueError("method is absent from the immutable suite manifest")
    if int(os.environ.get("WORLD_SIZE", "0")) <= 0:
        raise ValueError("runtime world size must be positive")


def enforce_runtime_hardware() -> list[str]:
    device_count = torch.cuda.device_count()
    if device_count <= 0:
        raise RuntimeError("checkpoint metric suite requires a positive visible H200 GPU count")
    names = [torch.cuda.get_device_name(index) for index in range(device_count)]
    if any("H200" not in name.upper() for name in names):
        raise RuntimeError("checkpoint metric suite requires H200 GPUs only")
    return names


def rank_probe_token_budget(global_tokens: int, world_size: int, rank: int) -> int:
    if global_tokens <= 0 or world_size <= 0:
        raise ValueError("global probe tokens and world size must be positive")
    if not 0 <= rank < world_size:
        raise ValueError("probe rank is outside the world size")
    per_rank, remainder = divmod(global_tokens, world_size)
    return per_rank + int(rank < remainder)


def probe_identity_key(identity: str) -> tuple[int, int, int]:
    sequence, position, token = identity.split(":", 2)
    return int(sequence), int(position), int(token)


def fixed_global_probe_rows(
    token_sequences: list[Any],
    sequence_ids: list[Any],
    *,
    source_sequences: int,
    sequence_length: int,
    sample_tokens: int,
    seed: int,
) -> tuple[list[str], torch.Tensor]:
    """Resolve one world-size-invariant sample from fixed global sequences."""
    shifted_per_sequence = int(sequence_length) - 1
    if source_sequences <= 0 or shifted_per_sequence <= 0 or sample_tokens <= 0:
        raise ValueError("fixed probe dimensions must be positive")
    candidate_count = int(source_sequences) * shifted_per_sequence
    if sample_tokens > candidate_count:
        raise ValueError("fixed probe exceeds its source population")
    selected = sorted(random.Random(int(seed)).sample(range(candidate_count), sample_tokens))
    selected_by_sequence: dict[int, list[int]] = {}
    for offset in selected:
        sequence, position = divmod(offset, shifted_per_sequence)
        selected_by_sequence.setdefault(sequence, []).append(position)
    rows: list[int] = []
    identities: list[str] = []
    flat_offset = 0
    for sequence_id, tokens in zip(sequence_ids, token_sequences, strict=True):
        sequence = int(sequence_id)
        for position in selected_by_sequence.get(sequence, []):
            if position >= len(tokens) - 1:
                raise RuntimeError("fixed probe position is absent from its packed sequence")
            rows.append(flat_offset + position)
            identities.append(f"{sequence}:{position}:{int(tokens[position])}")
        flat_offset += len(tokens)
    return identities, torch.tensor(rows, dtype=torch.int64)


def resolve_rank_fixed_probe(
    token_sequences: list[Any],
    sequence_ids: list[Any],
    *,
    source_sequences: int,
    sequence_length: int,
    sample_tokens: int,
    seed: int,
) -> tuple[list[str], torch.Tensor]:
    """Resolve the rank-local slice; global count is checked after artifact merge."""
    return fixed_global_probe_rows(
        token_sequences,
        sequence_ids,
        source_sequences=source_sequences,
        sequence_length=sequence_length,
        sample_tokens=sample_tokens,
        seed=seed,
    )


def input_token_budget_for_shifted_targets(
    shifted_targets: int, *, seq_len: int
) -> int | None:
    if shifted_targets == (2**63 - 1):
        return None
    if shifted_targets <= 0 or seq_len <= 1:
        raise ValueError("validation target and sequence length must be positive")
    sequence_count = (shifted_targets + seq_len - 2) // (seq_len - 1)
    return sequence_count * seq_len


def bridge_validation_assignment_counts(
    *,
    table: torch.Tensor,
    layer: int,
    expert_indices: torch.Tensor,
    num_experts: int,
) -> None:
    if table.ndim != 2 or table.shape[1] != num_experts or not 0 <= layer < table.shape[0]:
        raise ValueError("validation assignment bridge shape or layer is invalid")
    row = table[int(layer)]
    if bool((row == -1).all().item()):
        row.zero_()
    elif bool((row < 0).any().item()):
        raise ValueError("validation assignment bridge found a partially initialized row")
    counts = torch.bincount(
        torch.as_tensor(expert_indices, device=table.device, dtype=torch.int64).flatten(),
        minlength=num_experts,
    )
    row.add_(counts)


class OldAuxRoutingMomentBridge:
    """Expose V3 validator moments from the already-observed old-AUX dispatch."""

    def __init__(self, *, num_experts: int) -> None:
        if num_experts <= 0:
            raise ValueError("old-AUX routing bridge requires positive expert count")
        self.num_experts = int(num_experts)
        self._moments: dict[int, tuple[torch.Tensor, torch.Tensor, int]] = {}

    def reset(self) -> None:
        self._moments.clear()

    def update(self, *, layer: int, scores: torch.Tensor) -> None:
        if scores.ndim != 2 or scores.shape[1] != self.num_experts:
            raise ValueError("old-AUX authoritative score matrix has invalid shape")
        score_sum = scores.detach().sum(dim=0, dtype=torch.float64)
        score_sq_sum = scores.detach().square().sum(dim=0, dtype=torch.float64)
        score_count = int(scores.shape[0])
        if layer in self._moments:
            current_sum, current_sq_sum, current_count = self._moments[layer]
            current_sum.add_(score_sum)
            current_sq_sum.add_(score_sq_sum)
            self._moments[layer] = (
                current_sum,
                current_sq_sum,
                current_count + score_count,
            )
        else:
            self._moments[layer] = (score_sum, score_sq_sum, score_count)

    def read(self) -> dict[int, tuple[torch.Tensor, torch.Tensor, int]]:
        return dict(self._moments)


def install_old_aux_routing_moment_bridge(part: Any, bridge: OldAuxRoutingMomentBridge):
    if hasattr(part, "get_validation_routing_moments"):
        raise RuntimeError("old-AUX model unexpectedly already exposes routing moments")
    part.get_validation_routing_moments = bridge.read

    def restore() -> None:
        delattr(part, "get_validation_routing_moments")

    return restore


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
    original_resume_audit = getattr(base, "validate_checkpoint_resume_lr_state", None)
    spec.build_optimizers_fn = lambda *_args, **_kwargs: ValidationOnlyOptimizers()
    spec.build_lr_schedulers_fn = lambda *_args, **_kwargs: ValidationOnlySchedulers()
    if bool(config.validation.only) and original_resume_audit is not None:
        base.validate_checkpoint_resume_lr_state = lambda *_args, **_kwargs: {
            "skipped": True,
            "reason": "validation-only checkpoint restore",
        }

    def restore() -> None:
        spec.build_optimizers_fn = original_optimizer
        spec.build_lr_schedulers_fn = original_scheduler
        if original_resume_audit is not None:
            base.validate_checkpoint_resume_lr_state = original_resume_audit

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
    if hasattr(base, "build_canonical_global_dataloader"):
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
        return

    original_dataset = base.build_dataset
    original_dataloader = base.build_dataloader
    base.build_dataset = lambda *_args, **_kwargs: "validation-dataset-owned-by-suite"

    def build_old_aux_dataloader(**kwargs: Any) -> Any:
        return build_checkpoint_metric_dataloader(
            dataset_root=config.validation.dataset,
            tokenizer=kwargs["tokenizer"],
            rank=kwargs["rank"],
            world_size=kwargs["world_size"],
            batch_size=kwargs["batch_size"],
            seq_len=kwargs["seq_len"],
            context_len=kwargs.get("context_len"),
            data_files=config.validation.data_files,
            tokenizer_path=config.model.tokenizer_path,
            seed=config.validation.seed,
            num_workers=config.validation.num_workers,
            pin_memory=config.training.pin_memory,
            persistent_workers=False,
            snapshot_every_n_steps=None,
            runtime_shuffle=False,
            resume_from_environment=False,
            global_input_token_budget=input_token_budget_for_shifted_targets(
                configured_tokens, seq_len=int(kwargs["seq_len"])
            ),
        )

    base.build_dataloader = build_old_aux_dataloader
    try:
        yield
    finally:
        base.build_dataset = original_dataset
        base.build_dataloader = original_dataloader
        config.validation.tokens = original_runtime_tokens


@contextmanager
def historical_centroid_diagnostic_fp32(owner: Any):
    """Preserve the historical diagnostic's explicit FP32 arithmetic under AMP."""
    original = getattr(owner, "compute_centroidal_convergence_metrics", None)
    if not callable(original):
        yield
        return

    @wraps(original)
    def wrapped(moe_layer: Any, hidden_states: torch.Tensor, *args: Any, **kwargs: Any):
        with torch.autocast(device_type=hidden_states.device.type, enabled=False):
            return original(moe_layer, hidden_states, *args, **kwargs)

    owner.compute_centroidal_convergence_metrics = wrapped
    try:
        yield
    finally:
        owner.compute_centroidal_convergence_metrics = original


@contextmanager
def formal_v1_frozen_probe_cursor_adapter(model_part: Any):
    """Match Formal V3's frozen-probe cursor semantics for historical Formal V1."""
    inner_model = getattr(model_part, "model", None)
    layers = getattr(inner_model, "layers", None)
    if inner_model is None or layers is None:
        raise RuntimeError("Formal V1 model does not expose its historical inner layers")
    original = inner_model.forward

    @wraps(original)
    def wrapped(*args: Any, **kwargs: Any):
        if not bool(kwargs.get("freeze_routing_state", False)):
            return original(*args, **kwargs)
        cursor_owners = [inner_model, *list(layers)]
        snapshots = [
            {
                name: value
                for name, value in vars(owner).items()
                if name.endswith("_forward_id")
            }
            for owner in cursor_owners
        ]
        try:
            return original(*args, **kwargs)
        finally:
            for owner, snapshot in zip(cursor_owners, snapshots, strict=True):
                for name, value in snapshot.items():
                    setattr(owner, name, value)

    inner_model.forward = wrapped
    try:
        yield
    finally:
        inner_model.forward = original


def _validated_wandb_context() -> dict[str, str]:
    entity = os.environ.get("WANDB_ENTITY", "")
    project = os.environ.get("WANDB_PROJECT", "")
    group = os.environ.get("WANDB_GROUP", "")
    job_type = os.environ.get("WANDB_JOB_TYPE", "")
    display_name = os.environ.get("WANDB_NAME", "")
    service_id = os.environ.get("WANDB_RUN_ID", "")
    if (entity, project, group) != (
        WORKFLOW_WANDB_ENTITY,
        WORKFLOW_WANDB_PROJECT,
        WORKFLOW_VISIBLE_IDENTITY,
    ):
        raise RuntimeError("checkpoint metric W&B project/group is not canonical")
    try:
        suite_job_role(job_type)
    except ValueError as error:
        raise RuntimeError(str(error)) from error
    if not display_name or not service_id or service_id == display_name:
        raise RuntimeError("checkpoint metric W&B requires distinct display and service identities")
    if os.environ.get("WANDB_MODE") != "offline":
        raise RuntimeError(f"checkpoint metric {job_type} requires WANDB_MODE=offline")
    method = os.environ.get("FORMAL_V3_CHECKPOINT_METRIC_METHOD", "")
    expected_prefix = (
        f"{WORKFLOW_VISIBLE_IDENTITY}--{method}--"
    )
    if not display_name.startswith(expected_prefix):
        raise RuntimeError("checkpoint metric display identity does not match the selected method")
    return {
        "entity": entity,
        "project": project,
        "group": group,
        "job_type": job_type,
        "display_name": display_name,
        "service_id": service_id,
    }


class DeferredSuiteValidationLogger:
    """Capture the exact historical log call until the CPU finalizer owns W&B."""

    def __init__(self, log_dir: str, job_config: Any, tag: str | None = None) -> None:
        del log_dir
        context = _validated_wandb_context()
        self.tag = tag
        self.context = context
        self.job_config = job_config.to_dict()
        self.records: list[dict[str, Any]] = []
        self.closed = False

    def log(self, metrics: dict[str, Any], step: int) -> None:
        if self.closed:
            raise RuntimeError("deferred checkpoint metric logger is already closed")
        values = {
            (key if self.tag is None else f"{self.tag}/{key}"): value
            for key, value in metrics.items()
        }
        self.records.append({"step": int(step), "metrics": values})

    def close(self) -> None:
        if self.closed:
            return
        if len(self.records) != 1:
            raise RuntimeError("full validation must capture exactly one historical metric log")
        self.closed = True


class SuiteValidationWandBLogger:
    def __init__(self, log_dir: str, job_config: Any, tag: str | None = None) -> None:
        import wandb

        del log_dir
        self.wandb = wandb
        self.tag = tag
        context = _validated_wandb_context()
        entity = context["entity"]
        project = context["project"]
        group = context["group"]
        job_type = context["job_type"]
        display_name = context["display_name"]
        service_id = context["service_id"]
        mode = "offline"
        local_dir = Path(os.environ["METRIC_OUTPUT_ROOT"]) / display_name / "wandb"
        self.output_dir = local_dir.parent
        self.display_name = display_name
        self.job_type = job_type
        self.method = os.environ["FORMAL_V3_CHECKPOINT_METRIC_METHOD"]
        self._headline_values: dict[str, float | int] = {}
        local_dir.mkdir(parents=True, exist_ok=False)
        run = wandb.init(
            entity=entity,
            project=project,
            id=service_id,
            name=display_name,
            group=group,
            job_type=job_type,
            dir=str(local_dir),
            config=(dict(job_config) if isinstance(job_config, Mapping) else job_config.to_dict()),
            mode=mode,
            resume="never",
        )
        if run is None or str(run.id) != service_id:
            raise RuntimeError("checkpoint metric W&B service identity readback failed")
        self.run = run

    def log(self, metrics: dict[str, Any], step: int) -> None:
        values = {
            (key if self.tag is None else f"{self.tag}/{key}"): value
            for key, value in metrics.items()
        }
        self._headline_values.update(
            {
                key: value
                for key, value in values.items()
                if isinstance(value, (int, float)) and not isinstance(value, bool)
            }
        )
        self.wandb.log(values, step=step)

    def close(self) -> None:
        if self.wandb.run is None:
            return
        try:
            files = sorted(self.output_dir.glob("*.json"))
            tensor_files = sorted(self.output_dir.glob("*.pt"))
            metrics_enabled = (
                os.environ.get("FORMAL_V3_CHECKPOINT_METRICS_MODE", "enabled")
                == "enabled"
            )
            if metrics_enabled:
                window_artifact = self.output_dir / "window-counts.sqlite3"
                if (
                    not files
                    or not (self.output_dir / selected_manifest_basename()).is_file()
                    or not window_artifact.is_file()
                ):
                    raise RuntimeError("accepted validation JSON artifact manifest is missing")
                files.append(window_artifact)
                files.extend(tensor_files)
                artifact_suffix = "metrics-v1"
                artifact_type = "checkpoint-validation-metrics"
            else:
                if not (self.output_dir / "equivalence-global.json").is_file():
                    raise RuntimeError("disabled validation equivalence artifact is missing")
                if not tensor_files:
                    raise RuntimeError("disabled validation output probe artifact is missing")
                files.extend(tensor_files)
                artifact_suffix = "equivalence-v1"
                artifact_type = "checkpoint-validation-equivalence"
            artifact = self.wandb.Artifact(
                name=projected_wandb_artifact_name(
                    self.method,
                    "ckptmetrics",
                    _checkpoint_metrics_attempt(self.display_name, self.method),
                ),
                type=artifact_type,
                metadata={
                    "display_name": self.display_name,
                    "job_type": self.job_type,
                    "schema_version": 1,
                },
            )
            for path in files:
                artifact.add_file(str(path), name=path.name)
            table = self.wandb.Table(columns=["metric", "value"])
            for key, value in sorted(self._headline_values.items()):
                table.add_data(key, value)
            self.run.log({"checkpoint_metric_headlines": table})
            self.run.log_artifact(artifact)
            self.run.summary["checkpoint_metric_artifact"] = artifact.name
        finally:
            self.wandb.finish()


def _terminal_recovery_headlines(
    encoded_global: Mapping[str, Any], expected_layers: Sequence[str]
) -> dict[str, float | int]:
    scalar_records: dict[str, float | int] = {}
    for record in encoded_global["numeric_records"]:
        if record["shape"] != []:
            continue
        name = str(record["metric_name"])
        value = record["data"]
        if name in scalar_records or isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"invalid scalar metric record: {name}")
        if not math.isfinite(float(value)):
            raise ValueError(f"non-finite scalar metric record: {name}")
        scalar_records[name] = value

    required: dict[str, str] = {
        field: f"validation_metrics/{field}" for field in VALIDATION_SUMMARY_FIELDS
    }
    layers = sorted(
        {
            name.split("/")[1]
            for name in scalar_records
            if re.fullmatch(r"load_metrics_per_layer/[^/]+/maxvio", name)
        },
        key=int,
    )
    if layers != sorted(map(str, expected_layers), key=int):
        raise ValueError("terminal recovery layer identities are incomplete")
    for layer in layers:
        for field in ("maxvio", "mard", "cv"):
            required[f"val/checkpoint_metrics/layer_{layer}/load/{field}"] = (
                f"load_metrics_per_layer/{layer}/{field}"
            )
        for field in (
            "margin_mean",
            "gain_sum_mean",
            "selected_gain_entropy_mean",
            "override_rate",
            "bias_spread_ratio",
        ):
            required[f"val/checkpoint_metrics/layer_{layer}/routing/{field}"] = (
                f"routing_metrics_per_layer/{layer}/{field}"
            )
        required[f"val/checkpoint_metrics/layer_{layer}/output/pes_mean"] = (
            f"output_similarity_metrics_per_layer/{layer}/pes_mean"
        )
    for field in (
        "top1_accuracy",
        "top5_accuracy",
        "top10_accuracy",
        "sequence_nll_mean",
        "sequence_nll_std",
        "ece",
    ):
        required[f"val/checkpoint_metrics/prediction/{field}"] = (
            f"prediction_metrics/{field}"
        )
    required["val/checkpoint_metrics/dispatch_calls"] = "dispatch_calls"
    missing = [source for source in required.values() if source not in scalar_records]
    if missing:
        raise ValueError(f"terminal recovery is missing scalar metrics: {missing}")
    return {target: scalar_records[source] for target, source in required.items()}


def recover_checkpoint_metrics_terminal(
    source_output_root: str | Path,
    recovery_output_root: str | Path,
) -> dict[str, Any]:
    import wandb

    context = _validated_wandb_context()
    source_root = Path(source_output_root).resolve()
    recovery_root = Path(recovery_output_root).resolve()
    display_name = context["display_name"]
    method = os.environ["FORMAL_V3_CHECKPOINT_METRIC_METHOD"]
    if source_root.name != display_name:
        raise ValueError("terminal recovery source must equal the full run identity")
    if recovery_root.name != f"{display_name}--terminal-recovery-01":
        raise ValueError("terminal recovery destination identity is invalid")
    if recovery_root.exists():
        raise FileExistsError(recovery_root)
    manifest_path = source_root / selected_manifest_basename()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        manifest.get("display_name") != display_name
        or manifest.get("method") != method
        or manifest.get("job_type") != context["job_type"]
    ):
        raise ValueError("terminal recovery source identity is inconsistent")
    if manifest.get("service_run_id") == context["service_id"]:
        raise ValueError("terminal recovery requires a distinct W&B service identity")
    artifact_paths = _validated_manifest_artifacts(manifest_path, manifest)
    artifact_inputs = {manifest_path.name: manifest_path, **artifact_paths}
    source_inventory_before = {
        name: _file_inventory(path) for name, path in sorted(artifact_inputs.items())
    }
    contract = manifest["comparison_contract"]
    encoded_global = _load_validated_numeric_artifact(
        artifact_paths["dispatch-global.json"],
        evaluator_identity=contract["evaluator_identity"],
        checkpoint_identity=manifest["checkpoint"]["path"],
        data_identity={
            "manifest_path": manifest["dataset"]["manifest"],
            "files": manifest["dataset"]["manifest_files"],
        },
    )
    headlines = _terminal_recovery_headlines(
        encoded_global,
        list(manifest["probe"]["observed_layer_sample_identities"]),
    )
    artifact_name = projected_wandb_artifact_name(
        method, "ckptmetrics", _checkpoint_metrics_attempt(display_name, method)
    )

    recovery_root.mkdir(parents=False, exist_ok=False)
    wandb_dir = recovery_root / "wandb"
    wandb_dir.mkdir()
    run = wandb.init(
        entity=context["entity"],
        project=context["project"],
        id=context["service_id"],
        name=display_name,
        group=context["group"],
        job_type=context["job_type"],
        dir=str(wandb_dir),
        config={"terminal_recovery_source": str(source_root)},
        mode="offline",
        resume="never",
    )
    if run is None or str(run.id) != context["service_id"]:
        raise RuntimeError("terminal recovery W&B service identity readback failed")
    try:
        artifact = wandb.Artifact(
            name=artifact_name,
            type="checkpoint-validation-metrics",
            metadata={
                "display_name": display_name,
                "job_type": context["job_type"],
                "schema_version": 1,
                "terminal_recovery": True,
            },
        )
        for name, path in sorted(artifact_inputs.items()):
            artifact.add_file(str(path), name=name)
        table = wandb.Table(columns=["metric", "value"])
        for key, value in sorted(headlines.items()):
            table.add_data(key, value)
        run.log({"checkpoint_metric_headlines": table})
        run.log_artifact(artifact)
        run.summary["checkpoint_metric_artifact"] = artifact.name
    finally:
        wandb.finish()
    offline_runs = [path for path in wandb_dir.rglob("*.wandb") if path.stat().st_size > 0]
    if not offline_runs:
        raise RuntimeError("terminal recovery offline W&B bundle is missing")
    source_inventory_after = {
        name: _file_inventory(path) for name, path in sorted(artifact_inputs.items())
    }
    if source_inventory_after != source_inventory_before:
        raise RuntimeError("terminal recovery source inventory changed")
    result = {
        "schema_version": 1,
        "status": "PASS",
        "display_name": display_name,
        "source_output_root": str(source_root),
        "source_manifest": str(manifest_path),
        "artifact_name": artifact_name,
        "artifact_metadata_display_name": display_name,
        "headline_count": len(headlines),
        "source_artifacts": source_inventory_after,
        "offline_wandb_files": [
            _file_inventory(path, relative_to=recovery_root) for path in offline_runs
        ],
        "terminal_predicates": {
            "source_manifest_valid": True,
            "source_artifacts_immutable": True,
            "headlines_complete_and_finite": True,
            "artifact_logged": True,
            "summary_assigned": True,
            "wandb_finished": True,
            "offline_bundle_nonempty": True,
        },
    }
    write_json_artifact_atomic(recovery_root / selected_manifest_basename(), result)
    return result


def resolve_method_family(method: str) -> str:
    try:
        return str(load_suite_contract()["method_contracts"][method]["family"])
    except KeyError as error:
        raise ValueError(f"unknown method: {method}") from error


def require_validation_only_config(config: Any) -> None:
    if not bool(config.validation.only) or not bool(config.validation.enabled):
        raise ValueError("checkpoint metric suite requires validation.only and validation.enabled")


def enforce_validation_only_config(config: Any) -> None:
    if not bool(config.validation.only) or not bool(config.validation.enabled):
        raise ValueError("checkpoint metric suite requires validation.only and validation.enabled")
    require_validation_only_config(config)


def install_read_only_checkpoint_manager(base: Any):
    historical_manager = base.CheckpointManager

    class ReadOnlyCheckpointManager:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            job_config = kwargs.get("job_config")
            if job_config is None:
                raise RuntimeError("read-only checkpoint manager requires keyword job_config")
            if not bool(job_config.validation.only):
                raise RuntimeError("read-only checkpoint manager requires validation-only mode")
            checkpoint = job_config.checkpoint
            initial_path = str(getattr(checkpoint, "initial_load_path", "") or "")
            if initial_path != selected_checkpoint_path():
                raise RuntimeError("read-only checkpoint manager requires the selected numeric checkpoint")
            exclusions = set(getattr(checkpoint, "exclude_from_loading", ()) or ())
            if not {"optimizer", "lr_scheduler", "dataloader"}.issubset(exclusions):
                raise RuntimeError("read-only restore must exclude optimizer, lr_scheduler, and dataloader")
            if not bool(checkpoint.enable_checkpoint):
                raise RuntimeError("framework load capability must remain enabled inside read-only wrapper")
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

        def save(self, *_args: Any, **_kwargs: Any) -> None:
            raise RuntimeError("checkpoint metric suite is read-only; save is forbidden")

        def __getattr__(self, name: str) -> Any:
            return getattr(self._manager, name)

    base.CheckpointManager = ReadOnlyCheckpointManager

    def restore() -> None:
        base.CheckpointManager = historical_manager

    return restore


def _select_trainer(method: str):
    family = resolve_method_family(method)
    record = load_suite_contract()["method_contracts"][method]
    base = importlib.import_module(
        record.get("trainer_module", "flame.train_formal_v3")
    )
    if family == "paper_aligned":
        importlib.import_module("flame.train_formal_v3_aux_loss_paper_aligned")
    if model_module := record.get("model_module"):
        importlib.import_module(model_module)
    return base, lambda: None


def _install_suite_validation(base: Any, config: Any):
    original = base.run_validation
    original_aggregate_custom_metrics = base._aggregate_custom_metrics
    active_layer: ContextVar[int | None] = ContextVar("checkpoint_metric_layer", default=None)
    canonical_metric_layers: ContextVar[tuple[str, ...] | None] = ContextVar(
        "checkpoint_metric_canonical_layers", default=None
    )

    def aggregate_custom_metrics_on_canonical_schedule(
        custom_metric_accumulators: Mapping[str, Iterable[float]],
        parallel_dims: Any,
        world_mesh: Any,
        device: torch.device,
        keep_per_layer_router_bias: bool = False,
        prefix: str = "",
    ) -> dict[str, Any]:
        expected_layers = canonical_metric_layers.get()
        if expected_layers is None:
            raise RuntimeError("canonical model layers are unavailable during metric reduction")
        return aggregate_historical_metrics_on_canonical_schedule(
            original_aggregate_custom_metrics=original_aggregate_custom_metrics,
            custom_metric_accumulators=custom_metric_accumulators,
            parallel_dims=parallel_dims,
            world_mesh=world_mesh,
            device=device,
            expected_layers=expected_layers,
            last_value_prefixes=getattr(
                base, "_FORMAL_V1_LAST_VALUE_LAYER_PREFIXES", ()
            ),
            keep_per_layer_router_bias=keep_per_layer_router_bias,
            prefix=prefix,
        )

    base._aggregate_custom_metrics = aggregate_custom_metrics_on_canonical_schedule

    @wraps(original)
    def wrapped(**kwargs: Any) -> None:
        torch.cuda.reset_peak_memory_stats()
        observations = []
        hooks = []
        deferred_observer_errors: list[BaseException] = []

        def cleanup_hooks() -> None:
            first_error: BaseException | None = None
            while hooks:
                try:
                    hooks.pop().remove()
                except BaseException as error:
                    if first_error is None:
                        first_error = error
            if first_error is not None:
                raise first_error

        def add_hook(factory: Any) -> None:
            try:
                hooks.append(factory())
            except BaseException:
                cleanup_hooks()
                raise

        tokens: dict[int, list[Any]] = {}
        model_config = kwargs["model_parts"][0].config
        num_experts = int(model_config.num_experts)
        top_k = int(model_config.num_experts_per_tok)
        first_moe_layer = int(getattr(model_config, "num_dense_layers", 0))
        expected_layers = tuple(
            str(layer)
            for layer in range(first_moe_layer, int(model_config.num_hidden_layers))
        )
        if not expected_layers:
            raise RuntimeError("model config defines no canonical MoE layers")
        required_controls = (
            "within_sequence_token_frequency",
            "sequence_position_bucket_128",
            "original_document_length_bucket",
        )
        suite_contract = load_suite_contract()
        method = os.environ["FORMAL_V3_CHECKPOINT_METRIC_METHOD"]
        method_contract = suite_contract["method_contracts"][method]
        runtime_world_size = (
            torch.distributed.get_world_size()
            if torch.distributed.is_initialized()
            else 1
        )
        runtime_rank = (
            torch.distributed.get_rank()
            if torch.distributed.is_initialized()
            else 0
        )
        probe_tokens = int(suite_contract["probe_tokens"])
        probe_source_sequences = int(suite_contract["probe_source_sequences"])
        if probe_source_sequences <= 0:
            raise ValueError("shared-probe source sequence count must be positive")
        metrics_enabled = (
            os.environ.get("FORMAL_V3_CHECKPOINT_METRICS_MODE", "enabled") == "enabled"
        )
        equivalence_enabled = os.environ.get("FORMAL_V3_EQUIVALENCE_MODE", "0") == "1"
        if not metrics_enabled and not equivalence_enabled:
            raise RuntimeError("metrics-disabled validation requires explicit equivalence mode")
        equivalence_diagnostics = (
            os.environ.get("FORMAL_V3_EQUIVALENCE_DIAGNOSTICS", "0") == "1"
        )
        diagnostic_sequence_id = (
            int(suite_contract["equivalence_diagnostic_sequence_id"])
            if equivalence_diagnostics
            else None
        )
        equivalence_record = ForwardEquivalenceRecord(
            num_experts=num_experts,
            top_k=top_k,
            diagnostic_sequence_id=diagnostic_sequence_id,
        )
        accumulator = (
            FrozenValidationMetricAccumulator(
                num_experts=num_experts,
                window_tokens=(4096, 16384, 65536),
                histogram_contract={
                    "score": suite_contract["score_histogram"],
                    "margin": suite_contract["margin_histogram"],
                    "gain_sum": suite_contract["gain_sum_histogram"],
                },
                pattern_sample_tokens=probe_tokens,
                population_store_path=(
                    Path(os.environ["METRIC_OUTPUT_ROOT"])
                    / os.environ["WANDB_NAME"]
                    / f"population-rank-{runtime_rank:02d}.sqlite3"
                ),
            )
            if metrics_enabled
            else None
        )
        prediction_accumulator = (
            PredictionMetricAccumulator(max_targets=probe_tokens)
            if metrics_enabled
            else None
        )
        output_similarity_accumulator = (
            OutputSimilarityMetricAccumulator(
                sample_tokens_per_rank=probe_tokens,
                sample_seed=int(suite_contract["probe_seed"]),
                output_similarity_level=int(suite_contract["output_similarity_level"]),
                norm_quantile_percents=suite_contract["output_norm_quantile_percents"],
                canonical_layers=expected_layers,
            )
            if metrics_enabled
            else None
        )
        active_labels: ContextVar[torch.Tensor | None] = ContextVar(
            "checkpoint_metric_labels", default=None
        )
        active_assignment_table: ContextVar[torch.Tensor | None] = ContextVar(
            "checkpoint_metric_validation_assignment_counts", default=None
        )
        label_tokens: list[Any] = []
        assignment_tokens: list[Any] = []
        old_aux_bridge = (
            OldAuxRoutingMomentBridge(num_experts=num_experts)
            if method_contract["family"] == "formal_v1"
            else None
        )
        dispatch_calls = 0
        artifact_record: str | None = None
        shared_sample_identities: list[str] | None = None
        shared_sample_rows: torch.Tensor | None = None
        shared_sample_source: dict[str, Any] | None = None
        dispatch_provenance_source: Any = None
        dispatch_provenance_device_indices: torch.Tensor | None = None
        dispatch_provenance_fields: dict[str, Any] | None = None
        dispatch_provenance_equality_checks: list[torch.Tensor] = []

        def required_shared_sample() -> tuple[list[str], torch.Tensor] | None:
            nonlocal shared_sample_identities
            nonlocal shared_sample_rows
            nonlocal shared_sample_source
            provenance = current_batch_provenance()
            if provenance is None:
                return None
            if provenance is shared_sample_source:
                assert shared_sample_identities is not None
                assert shared_sample_rows is not None
                return shared_sample_identities, shared_sample_rows
            token_sequences = provenance["token_id"]
            sequence_ids = provenance["global_sequence_id"]
            identities, rows = resolve_rank_fixed_probe(
                token_sequences,
                sequence_ids,
                source_sequences=probe_source_sequences,
                sequence_length=int(config.validation.seq_len),
                sample_tokens=probe_tokens,
                seed=int(suite_contract["probe_seed"]),
            )
            shared_sample_identities = identities
            shared_sample_rows = rows
            shared_sample_source = provenance
            return shared_sample_identities, shared_sample_rows

        def collect_output_similarity(moe: Any, hidden_states: torch.Tensor) -> None:
            sample = required_shared_sample()
            if sample is None or output_similarity_accumulator is None:
                return
            identities, rows = sample
            output_similarity_accumulator.update(
                layer=active_layer.get(),
                moe_layer=moe,
                hidden_states=hidden_states,
                apply_activation=_apply_moe_activation,
                required_sample_identities=identities,
                required_sample_rows=rows,
            )

        def prepared_dispatch_provenance(
            provenance: dict[str, Any], routed_indices: torch.Tensor
        ) -> dict[str, Any]:
            nonlocal dispatch_provenance_source
            nonlocal dispatch_provenance_device_indices
            nonlocal dispatch_provenance_fields
            device_indices = routed_indices.detach().to(torch.int64)
            if dispatch_provenance_source is provenance:
                assert dispatch_provenance_device_indices is not None
                assert dispatch_provenance_fields is not None
                if dispatch_provenance_device_indices.shape != device_indices.shape:
                    raise ValueError("dispatch token indices changed shape within one batch")
                dispatch_provenance_equality_checks.append(
                    dispatch_provenance_device_indices.eq(device_indices).all()
                )
                return dispatch_provenance_fields
            cpu_indices = device_indices.to("cpu")
            flat_categories = [
                label for sequence in provenance["category"] for label in sequence
            ]
            flat_documents = [
                label for sequence in provenance["document_id"] for label in sequence
            ]
            flat_sequence_ids = [
                sequence_id
                for sequence_id, sequence in zip(
                    provenance["global_sequence_id"],
                    provenance["category"],
                    strict=True,
                )
                for _ in sequence
            ]
            flat_token_ids = [
                token for sequence in provenance["token_id"] for token in sequence
            ]
            flat_token_positions = [
                position
                for sequence in provenance["token_id"]
                for position in range(len(sequence))
            ]
            flat_token_frequencies: list[int] = []
            for sequence in provenance["token_id"]:
                sequence_counts = Counter(map(int, sequence))
                flat_token_frequencies.extend(
                    sequence_counts[int(token)] for token in sequence
                )
            flat_lengths = [
                length
                for sequence in provenance["original_document_length"]
                for length in sequence
            ]
            selected = cpu_indices.tolist()
            if selected and max(selected) >= len(flat_categories):
                raise ValueError("dispatch token index exceeds D003 provenance batch")

            def select(values: list[Any]) -> list[Any]:
                return [values[index] for index in selected]

            token_ids = select(flat_token_ids)
            positions = select(flat_token_positions)
            frequencies = select(flat_token_frequencies)
            lengths = select(flat_lengths)

            def length_bucket(length: int) -> str:
                for boundary in (64, 256, 1024, 4096):
                    if int(length) <= boundary:
                        return f"le_{boundary}"
                return "gt_4096"

            def frequency_bucket(frequency: int) -> str:
                for boundary in suite_contract[
                    "lexical_frequency_bucket_upper_bounds"
                ]:
                    if int(frequency) <= int(boundary):
                        return f"le_{boundary}"
                return "gt_16"

            sequence_ids = select(flat_sequence_ids)
            token_identities = [
                f"{sequence_id}:{position}:{int(token_id)}"
                for sequence_id, position, token_id in zip(
                    sequence_ids, positions, token_ids, strict=True
                )
            ]
            shared_sample = required_shared_sample()
            required_identities = None if shared_sample is None else shared_sample[0]
            row_by_identity = {
                identity: row for row, identity in enumerate(token_identities)
            }
            if required_identities is not None and any(
                identity not in row_by_identity for identity in required_identities
            ):
                raise RuntimeError("shared routing-pattern identity is absent from dispatch")
            dispatch_provenance_fields = {
                "categories": _encode_group_labels(select(flat_categories)),
                "document_ids": _encode_group_labels(select(flat_documents)),
                "global_sequence_ids": _encode_group_labels(sequence_ids),
                "token_ids": _encode_group_labels(token_ids),
                "pattern_sample_identities": (
                    None if required_identities is None else tuple(required_identities)
                ),
                "pattern_sample_rows": (
                    None
                    if required_identities is None
                    else torch.tensor(
                        [row_by_identity[identity] for identity in required_identities],
                        dtype=torch.int64,
                    )
                ),
                "control_labels": {
                    "within_sequence_token_frequency": _encode_group_labels(
                        frequency_bucket(value) for value in frequencies
                    ),
                    "sequence_position_bucket_128": _encode_group_labels(
                        str(
                            int(position)
                            // int(suite_contract["sequence_position_bucket_size"])
                        )
                        for position in positions
                    ),
                    "original_document_length_bucket": _encode_group_labels(
                        length_bucket(length) for length in lengths
                    ),
                },
            }
            dispatch_provenance_source = provenance
            dispatch_provenance_device_indices = device_indices.clone()
            return dispatch_provenance_fields

        class MetricLoggerProxy:
            def __getattr__(self, name: str) -> Any:
                return getattr(kwargs["metric_logger"], name)

            def log(self, *args: Any, **log_kwargs: Any) -> Any:
                nonlocal artifact_record
                if artifact_record is not None:
                    raise RuntimeError("checkpoint metric validation attempted a second log call")
                extra_metrics = log_kwargs.setdefault("extra_metrics", {})
                target_count = int(extra_metrics.get("val/shifted_target_count", 0))
                wall_time = float(extra_metrics.get("val/wall_time_sec", 0.0))
                if target_count <= 0 or wall_time <= 0:
                    raise RuntimeError("validation loss denominator or wall time is missing")
                extra_metrics["val/throughput_targets_per_sec"] = target_count / wall_time
                validation_summary = select_validation_summary(extra_metrics)
                rank = (
                    torch.distributed.get_rank()
                    if torch.distributed.is_initialized()
                    else 0
                )
                world_size = (
                    torch.distributed.get_world_size()
                    if torch.distributed.is_initialized()
                    else 1
                )
                output_root = Path(os.environ["METRIC_OUTPUT_ROOT"])
                display_name = os.environ["WANDB_NAME"]
                equivalence_rank_record = None
                equivalence_global_record = None
                if equivalence_enabled:
                    def write_local_equivalence() -> tuple[dict[str, Any], str]:
                        output_probe_path = (
                            output_root
                            / display_name
                            / f"equivalence-output-rank-{rank:02d}.pt"
                        )
                        output_probe_inventory = _write_tensor_artifact_atomic(
                            output_probe_path, equivalence_record.output_probe()
                        )
                        record = {
                            "rank": rank,
                            "mode": "enabled" if metrics_enabled else "disabled",
                            **equivalence_record.finalize(),
                            "output_probe_path": str(output_probe_path),
                            "output_probe_inventory": output_probe_inventory,
                        }
                        artifact_path = write_json_artifact_atomic(
                            output_root
                            / display_name
                            / f"equivalence-rank-{rank:02d}.json",
                            record,
                        )
                        return record, artifact_path

                    rank_equivalence, equivalence_rank_record = run_distributed_phase(
                        phase_id="EQUIVALENCE_LOCAL_WRITE",
                        local_work=write_local_equivalence,
                    )
                    rank_equivalences = gather_phase_payloads_to_root(
                        phase_id="EQUIVALENCE_GATHER", payload=rank_equivalence
                    )

                    def write_global_equivalence() -> str:
                        assert rank_equivalences is not None
                        checkpoint_path = Path(config.checkpoint.initial_load_path)
                        equivalence_global = {
                            "schema_version": 1,
                            "mode": "enabled" if metrics_enabled else "disabled",
                            "world_size": world_size,
                            "ranks": rank_equivalences,
                            "validation_summary": {
                                "val/lm_loss": validation_summary["val/lm_loss"],
                                "val/aux_loss": validation_summary["val/aux_loss"],
                            },
                            "checkpoint_inventory_before": getattr(
                                config,
                                "_checkpoint_metric_checkpoint_inventory_before",
                                None,
                            ),
                            "checkpoint_inventory_after": checkpoint_preflight_inventory(
                                checkpoint_path
                            ),
                        }
                        return write_json_artifact_atomic(
                            output_root / display_name / "equivalence-global.json",
                            equivalence_global,
                        )

                    equivalence_global_record = run_distributed_phase(
                        phase_id="EQUIVALENCE_ROOT_WRITE",
                        local_work=write_global_equivalence,
                        root_only=True,
                    )
                if not metrics_enabled:
                    artifact_record = equivalence_rank_record
                    extra_metrics["val/checkpoint_metrics/equivalence_dispatch_calls"] = (
                        dispatch_calls
                    )
                    if equivalence_global_record is not None:
                        extra_metrics[
                            "val/checkpoint_metrics/equivalence_global_recorded"
                        ] = 1
                    return run_distributed_phase(
                        phase_id="HISTORICAL_LOGGER_WRITE",
                        local_work=lambda: kwargs["metric_logger"].log(
                            *args, **log_kwargs
                        ),
                    )
                assert accumulator is not None
                assert prediction_accumulator is not None
                assert output_similarity_accumulator is not None

                def finalize_local() -> dict[str, Any]:
                    artifact = accumulator.finalize()
                    artifact["prediction_sufficient_statistics"] = (
                        prediction_accumulator.finalize()
                    )
                    artifact["checkpoint_diagnostics"] = collect_checkpoint_diagnostics(
                        kwargs["model_parts"]
                    )
                    artifact["output_similarity_sufficient_statistics_per_layer"] = (
                        output_similarity_accumulator.finalize()
                    )
                    artifact["output_similarity_level2_global_per_layer"] = dict(
                        output_similarity_accumulator.level2_global_metrics_per_layer
                    )
                    artifact.update(
                        {
                            "rank": rank,
                            "world_size": world_size,
                            "dispatch_calls": dispatch_calls,
                            "canonical_layers": list(expected_layers),
                            "runtime_resources_rank": {
                                "peak_memory_allocated_bytes": torch.cuda.max_memory_allocated(),
                                "peak_memory_reserved_bytes": torch.cuda.max_memory_reserved(),
                                "gpu_name": torch.cuda.get_device_name(
                                    torch.cuda.current_device()
                                ),
                            },
                            "scope": "rank_local_additive_sufficient_statistics",
                        }
                    )
                    return artifact

                local_artifact = run_distributed_phase(
                    phase_id="LOCAL_FINALIZE", local_work=finalize_local
                )

                def validate_local() -> dict[str, Any]:
                    return validate_local_artifact_envelope(
                        artifact=local_artifact,
                        expected_layers=expected_layers,
                        required_controls=required_controls,
                    )

                local_artifact = run_distributed_phase(
                    phase_id="LOCAL_ENVELOPE_VALIDATE", local_work=validate_local
                )
                if suite_job_role(os.environ["WANDB_JOB_TYPE"]) == "validation-full":
                    setattr(
                        config,
                        "_checkpoint_metric_full_stage",
                        {
                            "schema_version": 1,
                            "rank": rank,
                            "world_size": world_size,
                            "method": method,
                            "family": method_contract["family"],
                            "display_name": display_name,
                            "service_run_id": os.environ["WANDB_RUN_ID"],
                            "job_type": os.environ["WANDB_JOB_TYPE"],
                            "output_root": str(output_root),
                            "local_artifact": local_artifact,
                            "expected_layers": list(expected_layers),
                            "required_controls": list(required_controls),
                            "validation_summary": validation_summary,
                            "target_count": target_count,
                            "rank_local_wall_time_sec": wall_time,
                            "probe_tokens": probe_tokens,
                            "top_k": top_k,
                            "window_tokens": list(accumulator.window_tokens),
                            "bad_window_mard_thresholds": list(
                                suite_contract["bad_window_mard_thresholds"]
                            ),
                            "lexical_min_token_count": int(
                                suite_contract["lexical_min_token_count"]
                            ),
                            "checkpoint_path": str(config.checkpoint.initial_load_path),
                            "checkpoint_inventory_before": getattr(
                                config,
                                "_checkpoint_metric_checkpoint_inventory_before",
                                None,
                            ),
                            "manifest_path": _normalize_canonical_parquet_path(
                                suite_contract["dataset_root"], suite_contract["validation_manifest"]
                            ),
                            "tokenizer_path": str(config.model.tokenizer_path),
                        },
                    )
                    artifact_record = str(
                        output_root
                        / display_name
                        / "finalization-stage"
                        / f"rank-{rank:02d}.json"
                    )
                    extra_metrics.clear()
                    extra_metrics.update(validation_summary)
                    return run_distributed_phase(
                        phase_id="HISTORICAL_LOGGER_WRITE",
                        local_work=lambda: kwargs["metric_logger"].log(
                            *args, **log_kwargs
                        ),
                    )
                rank_artifacts = gather_phase_payloads_to_root(
                    phase_id="GATHER_RANK_ARTIFACTS", payload=local_artifact
                )
                global_artifact: dict[str, Any] | None = None

                def merge_validate_global() -> dict[str, Any]:
                    nonlocal global_artifact
                    assert rank_artifacts is not None
                    merged = merge_rank_artifacts(
                        rank_artifacts,
                        window_tokens=accumulator.window_tokens,
                        bad_window_mard_thresholds=suite_contract[
                            "bad_window_mard_thresholds"
                        ],
                        lexical_min_token_count=int(
                            suite_contract["lexical_min_token_count"]
                        ),
                        window_artifact_path=(
                            output_root / display_name / "window-counts.sqlite3"
                        ),
                    )
                    merged["canonical_layers"] = list(expected_layers)
                    merged["rank_count"] = world_size
                    merged["validation_metrics"] = dict(validation_summary)
                    merged["applicability"] = applicability_ledger()
                    rank_resources = [
                        artifact["runtime_resources_rank"] for artifact in rank_artifacts
                    ]
                    merged["runtime_resources"] = {
                        "per_rank": rank_resources,
                        "peak_memory_allocated_bytes_max": max(
                            int(record["peak_memory_allocated_bytes"])
                            for record in rank_resources
                        ),
                        "peak_memory_reserved_bytes_max": max(
                            int(record["peak_memory_reserved_bytes"])
                            for record in rank_resources
                        ),
                        "wall_time_sec": wall_time,
                        "shifted_targets": target_count,
                        "throughput_targets_per_sec": target_count / wall_time,
                    }
                    global_artifact = validate_global_artifact_envelope(
                        artifact=merged,
                        expected_layers=expected_layers,
                        expected_rank_count=world_size,
                        rank_artifacts=rank_artifacts,
                        expected_probe_count=probe_tokens,
                        top_k=top_k,
                        required_controls=required_controls,
                    )
                    return {
                        "headlines": project_suite_headlines(global_artifact),
                        "dispatch_calls": int(global_artifact["dispatch_calls"]),
                    }

                global_merge_result = run_distributed_phase(
                    phase_id="RANK0_MERGE_VALIDATE",
                    local_work=merge_validate_global,
                    root_only=True,
                    broadcast_payload=True,
                )
                global_headlines = global_merge_result["headlines"]
                local_artifact.pop(
                    "output_similarity_level2_global_per_layer", None
                )
                run_distributed_phase(
                    phase_id="POPULATION_STORE_CLOSE",
                    local_work=lambda: accumulator.close_population_store(remove=True),
                )
                local_artifact["population_store"] = {
                    "backend": "sqlite3",
                    "lifecycle": "temporary_removed_after_global_merge",
                }
                extra_metrics.clear()
                extra_metrics.update(validation_summary)
                extra_metrics.update(global_headlines)
                global_dispatch_calls = int(global_merge_result["dispatch_calls"])
                contract = load_suite_contract()
                manifest_path = Path(_normalize_canonical_parquet_path(
                    contract["dataset_root"], contract["validation_manifest"]
                ))
                checkpoint_path = Path(config.checkpoint.initial_load_path)
                manifest_files = [
                    line.strip()
                    for line in manifest_path.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
                data_identity = {
                    "manifest_path": str(manifest_path.resolve()),
                    "files": manifest_files,
                }
                evaluator_identity = _evaluator_identity()
                population_identity = f"{contract['dataset_root']}:{target_count}"
                artifact_path = output_root / display_name / f"dispatch-rank-{rank:02d}.json"
                local_target_count = next(
                    iter(local_artifact.get("routed_tokens_per_layer", {}).values()), 0
                )
                local_population_identity = (
                    f"{contract['dataset_root']}:rank={rank}:targets={local_target_count}"
                )

                def serialize_and_write_local() -> str:
                    encoded_local_artifact = serialize_numeric_artifact(
                        local_artifact,
                        population_type="rank_local_full",
                        population_identity=local_population_identity,
                        data_identity=data_identity,
                        checkpoint_identity=str(checkpoint_path),
                        evaluator_identity=evaluator_identity,
                    )
                    return write_json_artifact_atomic(
                        artifact_path, encoded_local_artifact
                    )

                artifact_record = run_distributed_phase(
                    phase_id="LOCAL_SERIALIZE_WRITE",
                    local_work=serialize_and_write_local,
                )

                def serialize_and_write_global() -> str:
                    if global_artifact is None:
                        raise RuntimeError(
                            "rank zero did not receive global metric artifacts"
                        )
                    encoded_global_artifact = serialize_numeric_artifact(
                        global_artifact,
                        population_type="full",
                        population_identity=population_identity,
                        data_identity=data_identity,
                        checkpoint_identity=str(checkpoint_path),
                        evaluator_identity=evaluator_identity,
                    )
                    return write_json_artifact_atomic(
                        output_root / display_name / "dispatch-global.json",
                        encoded_global_artifact,
                    )

                global_record = run_distributed_phase(
                    phase_id="RANK0_SERIALIZE_WRITE",
                    local_work=serialize_and_write_global,
                    root_only=True,
                    broadcast_payload=True,
                )
                def finalize_rank0_manifest() -> None:
                    if global_artifact is None:
                        raise RuntimeError("rank zero has no validated global artifact")
                    output_dir = output_root / display_name
                    tokenizer_path = Path(config.model.tokenizer_path)
                    checkpoint_inventory_before = getattr(
                        config, "_checkpoint_metric_checkpoint_inventory_before", None
                    )
                    checkpoint_inventory_after = checkpoint_preflight_inventory(checkpoint_path)
                    if checkpoint_inventory_before != checkpoint_inventory_after:
                        raise RuntimeError("checkpoint inventory changed during validation")
                    dispatch_files = sorted(output_dir.glob("dispatch-*.json"))
                    if len(dispatch_files) != world_size + 1:
                        raise RuntimeError("rank/global artifact set is incomplete after barrier")
                    window_artifact = output_dir / "window-counts.sqlite3"
                    if (
                        not window_artifact.is_file()
                        or window_artifact.stat().st_size
                        != int(global_artifact["window_artifact"]["size_bytes"])
                    ):
                        raise RuntimeError("window artifact identity is incomplete or changed")
                    equivalence_files = sorted(output_dir.glob("equivalence-*.json"))
                    equivalence_output_files = sorted(
                        output_dir.glob("equivalence-output-rank-*.pt")
                    )
                    if equivalence_enabled and len(equivalence_files) != world_size + 1:
                        raise RuntimeError("rank/global equivalence artifact set is incomplete")
                    if equivalence_enabled and len(equivalence_output_files) != world_size:
                        raise RuntimeError("rank equivalence output artifact set is incomplete")
                    if not equivalence_enabled and (
                        equivalence_files or equivalence_output_files
                    ):
                        raise RuntimeError(
                            "normal validation output contains unexpected equivalence artifacts"
                        )
                    artifact_files = [
                        *dispatch_files,
                        *equivalence_files,
                        *equivalence_output_files,
                        window_artifact,
                    ]
                    file_inventory = {
                        path.name: _file_inventory(path) for path in artifact_files
                    }
                    tokenizer_configuration = {"files": _tree_inventory(tokenizer_path)}
                    runtime_provenance = {
                        "python": platform.python_version(),
                        "torch": torch.__version__,
                        "cuda_runtime": torch.version.cuda,
                        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                        "gpu_names": [
                            torch.cuda.get_device_name(index)
                            for index in range(torch.cuda.device_count())
                        ],
                        "world_size": world_size,
                        "per_gpu_batch_size": int(config.validation.batch_size),
                    }
                    observed_probe_records = global_artifact[
                        "output_similarity_sufficient_statistics_per_layer"
                    ]
                    if set(observed_probe_records) != set(expected_layers):
                        raise RuntimeError("observed probe identities missed one or more layers")
                    if any(
                        int(record["sample_token_count"]) != int(contract["probe_tokens"])
                        for record in observed_probe_records.values()
                    ):
                        raise RuntimeError("observed probe token count differs from the contract")
                    probe_identity = {
                        "seed": contract["probe_seed"],
                        "tokens": contract["probe_tokens"],
                        "source_sequences": contract["probe_source_sequences"],
                        "selection": "seeded_without_replacement_first_fixed_validation_sequences",
                        "observed_layer_sample_identities": {
                            layer: record["sample_identities"]
                            for layer, record in sorted(observed_probe_records.items())
                        },
                    }
                    probe_identities = next(
                        iter(probe_identity["observed_layer_sample_identities"].values())
                    )
                    if any(
                        identities != probe_identities
                        for identities in probe_identity["observed_layer_sample_identities"].values()
                    ):
                        raise RuntimeError("observed probe identities differ across layers")
                    comparison_contract, runtime_provenance = build_comparison_contract(
                        dataset_manifest_path=str(manifest_path.resolve()),
                        dataset_manifest_files=manifest_files,
                        tokenizer_path=str(tokenizer_path.resolve()),
                        tokenizer_configuration=tokenizer_configuration,
                        seq_len=int(contract["seq_len"]),
                        precision=str(contract["precision"]),
                        population_identity={
                            "dataset_root": contract["dataset_root"],
                            "shifted_targets": target_count,
                        },
                        probe_identities=probe_identities,
                        evaluator_identity=evaluator_identity,
                        runtime_compatibility=contract["runtime_compatibility"],
                        runtime_provenance=runtime_provenance,
                    )
                    metric_manifest = {
                        "schema_version": 1,
                        "method": os.environ["FORMAL_V3_CHECKPOINT_METRIC_METHOD"],
                        "display_name": display_name,
                        "service_run_id": os.environ["WANDB_RUN_ID"],
                        "job_type": os.environ["WANDB_JOB_TYPE"],
                        "checkpoint": {
                            "path": str(checkpoint_path),
                            "metadata_inventory": _file_inventory(checkpoint_path / ".metadata"),
                            "read_only": True,
                            "inventory_before": checkpoint_inventory_before,
                            "inventory_after": checkpoint_inventory_after,
                        },
                        "dataset": {
                            "root": contract["dataset_root"],
                            "manifest": str(manifest_path),
                            "manifest_files": manifest_files,
                            "actual_shifted_targets": target_count,
                        },
                        "tokenizer": {
                            "path": str(tokenizer_path),
                            "configuration": tokenizer_configuration,
                        },
                        "probe": probe_identity,
                        "environment": runtime_provenance,
                        "comparison_contract": comparison_contract,
                        "comparison_validation": {
                            "status": "PENDING_ALL_PERSISTED_MANIFESTS",
                            "reason": (
                                "cross-method equality is validated after "
                                f"{WORKFLOW_METHOD_COUNT} independent full manifests exist"
                            ),
                        },
                        "applicability": applicability_ledger(),
                        "artifact_files": file_inventory,
                        "global_artifact_path": global_record,
                    }
                    write_json_artifact_atomic(
                        output_dir / selected_manifest_basename(), metric_manifest
                    )
                run_distributed_phase(
                    phase_id="RANK0_MANIFEST_WANDB",
                    local_work=finalize_rank0_manifest,
                    root_only=True,
                )
                extra_metrics["val/checkpoint_metrics/dispatch_calls"] = int(
                    global_dispatch_calls
                )
                return run_distributed_phase(
                    phase_id="HISTORICAL_LOGGER_WRITE",
                    local_work=lambda: kwargs["metric_logger"].log(
                        *args, **log_kwargs
                    ),
                )

        def consume(observation: Any) -> None:
            nonlocal dispatch_calls
            if observation.layer is None or observation.token_indices is None:
                return
            expert_indices = observation.expert_indices.detach()
            router_scores = observation.router_scores.detach()
            token_indices = observation.token_indices.detach()
            if expert_indices.numel() % top_k:
                return
            token_rows = token_indices.reshape(-1, top_k)
            # Ignore diagnostic all-expert/PES calls. The actual dispatch has
            # one repeated token ID across every selected slot.
            if not torch.all(token_rows.eq(token_rows[:, :1])):
                return
            if old_aux_bridge is not None:
                if observation.base_scores is None:
                    raise RuntimeError("old-AUX authoritative full router scores are unavailable")
                old_aux_bridge.update(
                    layer=int(observation.layer), scores=observation.base_scores
                )
            routed_router_inputs = (
                observation.router_inputs.index_select(
                    0,
                    token_rows[:, 0].to(
                        observation.router_inputs.device, torch.int64
                    ),
                )
                if observation.router_inputs is not None
                else None
            )
            if equivalence_enabled:
                equivalence_record.update_dispatch(
                    layer=int(observation.layer),
                    token_indices=token_indices,
                    expert_indices=expert_indices,
                    gains=router_scores,
                    router_inputs=(
                        routed_router_inputs
                        if equivalence_diagnostics and int(observation.layer) == 0
                        else None
                    ),
                )
            if not metrics_enabled:
                if method_contract["family"] == "formal_v1":
                    assignment_table = active_assignment_table.get()
                    if assignment_table is None:
                        raise RuntimeError("old-AUX validator assignment table is unavailable")
                    bridge_validation_assignment_counts(
                        table=assignment_table,
                        layer=int(observation.layer),
                        expert_indices=expert_indices,
                        num_experts=num_experts,
                    )
                dispatch_calls += 1
                return
            provenance = current_batch_provenance()
            categories = None
            document_ids = None
            global_sequence_ids = None
            routed_token_ids = None
            pattern_sample_identities = None
            pattern_sample_rows = None
            control_labels = None
            if provenance is not None:
                prepared = prepared_dispatch_provenance(
                    provenance, token_rows[:, 0]
                )
                categories = prepared["categories"]
                document_ids = prepared["document_ids"]
                global_sequence_ids = prepared["global_sequence_ids"]
                routed_token_ids = prepared["token_ids"]
                pattern_sample_identities = prepared["pattern_sample_identities"]
                pattern_sample_rows = prepared["pattern_sample_rows"]
                control_labels = prepared["control_labels"]
            if metrics_enabled:
                assert accumulator is not None
                accumulator.update_dispatch(
                    layer=int(observation.layer),
                    expert_indices=expert_indices.reshape(-1, top_k),
                    router_scores=router_scores.reshape(-1, top_k),
                    categories=categories,
                    document_ids=document_ids,
                    global_sequence_ids=global_sequence_ids,
                    token_ids=routed_token_ids,
                    base_scores=observation.base_scores,
                    selection_scores=observation.selection_scores,
                    score_convention=observation.score_convention,
                    score_activation=method_contract["score_representation"],
                    router_inputs=routed_router_inputs,
                    control_labels=control_labels,
                    pattern_sample_identities=pattern_sample_identities,
                    pattern_sample_rows=pattern_sample_rows,
                )
            if method_contract["family"] == "formal_v1":
                assignment_table = active_assignment_table.get()
                if assignment_table is None:
                    raise RuntimeError("old-AUX validator assignment table is unavailable")
                bridge_validation_assignment_counts(
                    table=assignment_table,
                    layer=int(observation.layer),
                    expert_indices=expert_indices,
                    num_experts=num_experts,
                )
            dispatch_calls += 1

        def before(module: Any, _args: tuple[Any, ...]) -> None:
            if (
                equivalence_enabled
                and equivalence_diagnostics
                and int(module.layer_idx) == 0
                and _args
                and isinstance(_args[0], torch.Tensor)
            ):
                equivalence_record.record_stage(
                    layer=int(module.layer_idx), stage="block_input", tensor=_args[0]
                )
            tokens.setdefault(id(module), []).append(active_layer.set(int(module.layer_idx)))

        def after(module: Any, _args: tuple[Any, ...], _output: Any) -> None:
            stack = tokens.get(id(module), [])
            if stack:
                active_layer.reset(stack.pop())

        for part in kwargs["model_parts"]:
            for module in part.modules():
                if isinstance(getattr(module, "layer_idx", None), int):
                    add_hook(lambda module=module: module.register_forward_pre_hook(before))
                    add_hook(
                        lambda module=module: module.register_forward_hook(
                            after, always_call=True
                        )
                    )
                    if (
                        equivalence_enabled
                        and equivalence_diagnostics
                        and int(module.layer_idx) == 0
                    ):
                        for stage, child in (
                            ("attention_norm_output", getattr(module, "attn_norm", None)),
                            ("attention_output", getattr(module, "attn", None)),
                            ("moe_norm_output", getattr(module, "mlp_norm", None)),
                        ):
                            if child is None:
                                continue

                            def capture_stage(
                                _child: Any,
                                _child_args: tuple[Any, ...],
                                output: Any,
                                *,
                                __layer: int = int(module.layer_idx),
                                __stage: str = stage,
                            ) -> None:
                                del _child
                                if __stage == "moe_norm_output":
                                    for input_stage, input_index in (
                                        ("moe_norm_hidden_input", 0),
                                        ("moe_norm_residual_input", 1),
                                    ):
                                        if (
                                            len(_child_args) <= input_index
                                            or not isinstance(
                                                _child_args[input_index], torch.Tensor
                                            )
                                        ):
                                            raise RuntimeError(
                                                f"equivalence diagnostic stage {input_stage} has no tensor input"
                                            )
                                        equivalence_record.record_stage(
                                            layer=__layer,
                                            stage=input_stage,
                                            tensor=_child_args[input_index],
                                        )
                                value = output[0] if isinstance(output, tuple) else output
                                if not isinstance(value, torch.Tensor):
                                    raise RuntimeError(
                                        f"equivalence diagnostic stage {__stage} has no tensor output"
                                    )
                                equivalence_record.record_stage(
                                    layer=__layer, stage=__stage, tensor=value
                                )

                            add_hook(
                                lambda child=child, capture_stage=capture_stage: child.register_forward_hook(
                                    capture_stage
                                )
                            )
            inner_model = getattr(part, "model", None)
            output_head = getattr(part, "lm_head", None)
            if inner_model is not None and output_head is not None:
                def capture_labels(
                    _module: Any,
                    args: tuple[Any, ...],
                    hook_kwargs: dict[str, Any],
                ) -> tuple[tuple[Any, ...], dict[str, Any]]:
                    del _module
                    if old_aux_bridge is not None:
                        old_aux_bridge.reset()
                    labels = hook_kwargs.get("labels")
                    if equivalence_enabled:
                        for name in (
                            "input_ids",
                            "labels",
                            "position_ids",
                            "cu_seqlens",
                        ):
                            equivalence_record.update_tensor(name, hook_kwargs.get(name))
                    label_tokens.append(active_labels.set(labels))
                    assignment_tokens.append(
                        active_assignment_table.set(
                            hook_kwargs.get("validation_assignment_counts")
                        )
                    )
                    return args, hook_kwargs

                def clear_labels(
                    _module: Any,
                    _args: tuple[Any, ...],
                    _hook_kwargs: dict[str, Any],
                    output: Any,
                ) -> None:
                    if equivalence_enabled:
                        equivalence_record.record_losses(
                            lm_loss=getattr(output, "lm_loss", None),
                            aux_loss=getattr(output, "aux_loss", None),
                        )
                    if label_tokens:
                        active_labels.reset(label_tokens.pop())
                    if assignment_tokens:
                        active_assignment_table.reset(assignment_tokens.pop())

                def collect_prediction(
                    _module: Any,
                    _args: tuple[Any, ...],
                    output: Any,
                    *,
                    __head: Any = output_head,
                ) -> None:
                    labels = active_labels.get()
                    hidden = getattr(output, "last_hidden_state", None)
                    shared_sample = required_shared_sample()
                    if (
                        equivalence_enabled
                        and labels is not None
                        and hidden is not None
                        and shared_sample is not None
                    ):
                        required_identities, selected_rows = shared_sample
                        if selected_rows is not None:
                            flat_hidden = hidden.detach().reshape(-1, hidden.shape[-1])
                            equivalence_record.update_text(
                                "probe_identities",
                                required_identities,
                            )
                            equivalence_record.update_tensor(
                                "output_probe",
                                flat_hidden.index_select(
                                    0,
                                    selected_rows.to(flat_hidden.device),
                                ).to(torch.float32),
                            )
                    if (
                        metrics_enabled
                        and prediction_accumulator is not None
                        and labels is not None
                        and hidden is not None
                        and shared_sample is not None
                        and prediction_accumulator.target_count
                        < prediction_accumulator.max_targets
                    ):
                        required_identities, selected_rows = shared_sample
                        prediction_accumulator.update(
                            hidden=hidden,
                            labels=labels,
                            weight=__head.weight,
                            bias=__head.bias,
                            required_sample_identities=required_identities,
                            required_sample_rows=selected_rows,
                        )

                add_hook(
                    lambda part=part: part.register_forward_pre_hook(
                        capture_labels, with_kwargs=True
                    )
                )
                add_hook(
                    lambda part=part: part.register_forward_hook(
                        clear_labels, with_kwargs=True, always_call=True
                    )
                )
                add_hook(
                    lambda inner_model=inner_model: inner_model.register_forward_hook(
                        collect_prediction
                    )
                )

        restore_old_aux_bridge = lambda: None
        try:
            if old_aux_bridge is not None:
                restore_old_aux_bridge = install_old_aux_routing_moment_bridge(
                    kwargs["model_parts"][0], old_aux_bridge
                )
            observer_descriptor = resolve_family_observer(method, suite_contract)
            route_owner = importlib.import_module(observer_descriptor.route_module)
            dispatch_owner = importlib.import_module(observer_descriptor.dispatch_module)
            score_extractor = build_route_score_extractor(observer_descriptor)
        except BaseException:
            cleanup_hooks()
            raise
        canonical_layers_token = canonical_metric_layers.set(expected_layers)
        validation_error: BaseException | None = None
        try:
            with validation_dataloader_adapter(
                base, config
            ), canonical_validation_fla_rmsnorm_schedule():
                cursor_context = (
                    formal_v1_frozen_probe_cursor_adapter(kwargs["model_parts"][0])
                    if method_contract["family"] == "formal_v1"
                    else nullcontext()
                )
                with cursor_context, historical_centroid_diagnostic_fp32(route_owner):
                    with observe_typed_route_and_dispatch(
                        route_owner=route_owner,
                        route_attribute=observer_descriptor.route_attribute,
                        dispatch_owner=dispatch_owner,
                        dispatch_attribute=observer_descriptor.dispatch_attribute,
                        dispatch_kind=observer_descriptor.dispatch_kind,
                        layer_getter=active_layer.get,
                        score_extractor=score_extractor,
                        on_observation=consume,
                        on_error=deferred_observer_errors.append,
                        on_route_input=collect_output_similarity if metrics_enabled else None,
                    ):
                        original(**{**kwargs, "metric_logger": MetricLoggerProxy()})

            def validate_deferred_observer_errors() -> dict[str, int]:
                if deferred_observer_errors:
                    first = deferred_observer_errors[0]
                    raise RuntimeError(
                        "deferred checkpoint-metric observer failure: "
                        f"{type(first).__name__}: {first}"
                    ) from first
                if dispatch_provenance_equality_checks and not bool(
                    torch.stack(dispatch_provenance_equality_checks).all().item()
                ):
                    raise RuntimeError(
                        "dispatch token indices changed within a canonical validation batch"
                    )
                return {"observer_error_count": 0}

            run_distributed_phase(
                phase_id="OBSERVER_POST_FORWARD_VALIDATE",
                local_work=validate_deferred_observer_errors,
            )
        except BaseException as error:
            validation_error = error

        def reset_label_contexts() -> None:
            first_error: BaseException | None = None
            while label_tokens:
                try:
                    active_labels.reset(label_tokens.pop())
                except BaseException as error:
                    if first_error is None:
                        first_error = error
            if first_error is not None:
                raise first_error

        def reset_assignment_contexts() -> None:
            first_error: BaseException | None = None
            while assignment_tokens:
                try:
                    active_assignment_table.reset(assignment_tokens.pop())
                except BaseException as error:
                    if first_error is None:
                        first_error = error
            if first_error is not None:
                raise first_error

        cleanup_actions: list[Callable[[], Any]] = [
            lambda: canonical_metric_layers.reset(canonical_layers_token),
        ]
        if accumulator is not None:
            cleanup_actions.append(
                lambda: accumulator.close_population_store(remove=False)
            )
        cleanup_actions.extend(
            (
                cleanup_hooks,
                lambda: active_layer.set(None),
                reset_label_contexts,
                reset_assignment_contexts,
                restore_old_aux_bridge,
            )
        )
        if validation_error is None:
            run_validation_cleanup_phase(
                validation_error=None,
                cleanup_actions=cleanup_actions,
            )
        else:
            for cleanup_action in cleanup_actions:
                cleanup_action()
            raise validation_error

        if artifact_record is None:
            raise RuntimeError("checkpoint metric validation produced no accepted log/artifact")

    base.run_validation = wrapped

    def restore() -> None:
        base.run_validation = original
        base._aggregate_custom_metrics = original_aggregate_custom_metrics

    return restore


def _require_syncable_offline_validation(base: Any):
    """Install the suite's syncable offline W&B contract."""
    original_prepare = base._prepare_formal_v3_wandb_contract
    original_require = base._require_formal_v3_wandb_logger
    original_logger = base.titan_metrics.WandBLogger
    original_processor_close = base.titan_metrics.MetricsProcessor.close

    def prepare(job_config: Any) -> None:
        if not bool(getattr(job_config.metrics, "enable_wandb", False)):
            raise RuntimeError("checkpoint metric validation requires W&B logging")
        job_type = os.environ.get("WANDB_JOB_TYPE")
        try:
            job_role = suite_job_role(str(job_type))
        except ValueError as error:
            raise RuntimeError(str(error)) from error
        expected_mode = "offline"
        if os.environ.get("WANDB_MODE") != expected_mode:
            raise RuntimeError(
                f"checkpoint metric {job_type} requires WANDB_MODE={expected_mode}"
            )
        if os.environ.get("WANDB_GROUP") != WORKFLOW_VISIBLE_IDENTITY:
            raise RuntimeError("checkpoint metric validation requires the canonical W&B group")
        base.titan_metrics.WandBLogger = (
            DeferredSuiteValidationLogger
            if job_role == "validation-full"
            else SuiteValidationWandBLogger
        )

    def require(metric_processor: Any, job_config: Any, parallel_dims: Any) -> None:
        if not bool(getattr(job_config.metrics, "enable_wandb", False)):
            raise RuntimeError("checkpoint metric validation requires W&B logging")
        should_log = bool(getattr(job_config.metrics, "save_for_all_ranks", False)) or (
            torch.distributed.get_rank()
            == base.titan_metrics._get_metrics_rank(parallel_dims, job_config)
        )
        logger_type = (
            DeferredSuiteValidationLogger
            if suite_job_role(os.environ["WANDB_JOB_TYPE"]) == "validation-full"
            else SuiteValidationWandBLogger
        )
        if should_log and not isinstance(metric_processor.logger, logger_type):
            raise RuntimeError("checkpoint metric offline W&B logger initialization failed closed")
        setattr(job_config, "_checkpoint_metric_processor", metric_processor)

    base._prepare_formal_v3_wandb_contract = prepare
    base._require_formal_v3_wandb_logger = require

    def close_with_canonical_outcome(metric_processor: Any) -> Any:
        return run_distributed_phase(
            phase_id="WANDB_CLOSE",
            local_work=lambda: original_processor_close(metric_processor),
        )

    base.titan_metrics.MetricsProcessor.close = close_with_canonical_outcome

    def restore() -> None:
        base._prepare_formal_v3_wandb_contract = original_prepare
        base._require_formal_v3_wandb_logger = original_require
        base.titan_metrics.WandBLogger = original_logger
        base.titan_metrics.MetricsProcessor.close = original_processor_close

    return restore


def main() -> None:
    if len(sys.argv) >= 2 and sys.argv[1] == "--recover-checkpoint-metrics-terminal":
        if len(sys.argv) != 4:
            raise SystemExit(
                "--recover-checkpoint-metrics-terminal requires SOURCE_OUTPUT_ROOT "
                "RECOVERY_OUTPUT_ROOT"
            )
        recover_checkpoint_metrics_terminal(sys.argv[2], sys.argv[3])
        return
    if len(sys.argv) >= 2 and sys.argv[1] == "--finalize-validation":
        if len(sys.argv) != 3:
            raise SystemExit("--finalize-validation requires STAGE_DIRECTORY")
        finalize_persisted_validation_run(sys.argv[2])
        return
    if len(sys.argv) >= 2 and sys.argv[1] == "--compare-same-method-acceleration":
        if len(sys.argv) != 5:
            raise SystemExit(
                "--compare-same-method-acceleration requires OUTPUT_PATH "
                "REFERENCE_MANIFEST CANDIDATE_MANIFEST"
            )
        finalize_persisted_same_method_acceleration(
            sys.argv[3], sys.argv[4], sys.argv[2]
        )
        return
    if len(sys.argv) >= 2 and sys.argv[1] == "--compare-equivalence":
        if len(sys.argv) != 5:
            raise SystemExit(
                "--compare-equivalence requires OUTPUT_PATH DISABLED_PATH ENABLED_PATH"
            )
        finalize_persisted_equivalence(sys.argv[3], sys.argv[4], sys.argv[2])
        return
    if len(sys.argv) >= 2 and sys.argv[1] == "--finalize-comparison":
        if len(sys.argv) != 9:
            raise SystemExit(
                "--finalize-comparison requires OUTPUT_PATH and exactly six manifest paths"
            )
        finalize_persisted_suite_comparison(
            sys.argv[3:9],
            sys.argv[2],
            expected_methods=load_suite_contract()["method_contracts"],
        )
        return
    method = os.environ.get("FORMAL_V3_CHECKPOINT_METRIC_METHOD", "").strip()
    base, restore_train_spec = _select_trainer(method)
    restorers = [restore_train_spec]
    try:
        base.init_logger()
        config = base.JobConfig()
        config.parse_args()
        enforce_validation_only_config(config)
        contract = load_suite_contract()
        enforce_suite_contract(config, method, contract)
        enforce_runtime_hardware()
        checkpoint_path = Path(config.checkpoint.initial_load_path)
        if not validate_checkpoint_complete(checkpoint_path):
            raise RuntimeError("checkpoint failed the canonical completeness check")
        if int(os.environ.get("RANK", "0")) == 0:
            checkpoint_inventory_before = checkpoint_preflight_inventory(checkpoint_path)
            if not checkpoint_inventory_before["complete"]:
                raise RuntimeError("checkpoint failed the canonical completeness check")
            setattr(
                config,
                "_checkpoint_metric_checkpoint_inventory_before",
                checkpoint_inventory_before,
            )
        restorers.append(_install_suite_validation(base, config))
        restorers.append(_require_syncable_offline_validation(base))
        base._prepare_formal_v3_wandb_contract(config)
        restorers.append(install_validation_only_builders(base, config))
        restorers.append(install_read_only_checkpoint_manager(base))
        base.main(config)
        if suite_job_role(os.environ["WANDB_JOB_TYPE"]) == "validation-full":
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                torch.distributed.destroy_process_group()
            persist_full_validation_stage(config)
    finally:
        for restore in reversed(restorers):
            restore()
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
