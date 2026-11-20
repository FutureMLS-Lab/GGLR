"""Validation-only entry point for the six-checkpoint geometric atlas.

The implementation deliberately wraps the proven Formal V3 validation call. It
observes the route chosen by the method contract and never changes the model
forward, score, gain, dispatch, checkpoint, or D003 stream.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import ExitStack, nullcontext
from contextvars import ContextVar
from functools import lru_cache, wraps
import importlib
import os
from pathlib import Path
import tempfile
from typing import Any

import torch
import yaml

from flame.formal_v3_checkpoint_metric_data import current_batch_provenance
from flame.formal_v3_checkpoint_metrics import (
    DispatchObservation,
    observe_typed_route_and_dispatch,
    write_json_artifact_atomic,
)
from flame.train_anonymous_moe_open_source_resume_validation_v1_checkpoint_metrics import (
    OldAuxRoutingMomentBridge,
    bridge_validation_assignment_counts,
    build_route_score_extractor,
    checkpoint_preflight_inventory,
    formal_v1_frozen_probe_cursor_adapter,
    gather_phase_payloads_to_root,
    historical_centroid_diagnostic_fp32,
    install_old_aux_routing_moment_bridge,
    install_read_only_checkpoint_manager,
    install_validation_only_builders,
    run_distributed_phase,
    validation_dataloader_adapter,
    selected_checkpoint_path,
    selected_manifest_basename,
)
from flame.formal_v3_geometric_atlas import (
    CATEGORY_SHUFFLE_SEED,
    GEOMETRY_PROBE_TOKENS,
    GEOMETRY_SAMPLE_SEED,
    GEOMETRY_SAMPLE_TOKENS,
    GEOMETRY_SCHEMA_VERSION,
    GEOMETRY_SOURCE_SEQUENCES,
    GeometryAccumulator,
    attach_router_row_geometry,
    local_geometry_sample_rows,
    merge_rank_geometry,
    router_row_geometry,
    router_row_not_applicable,
)
from scripts.formal_v3_run_yaml import validate_checkpoint_complete


_CONTRACT_PATH = (
    Path(__file__).resolve().parents[1]
    / "configs"
    / "anonymous_moe_open_source_resume_validation_v1_geometric_atlas"
    / "metric_suite.yaml"
)
VISIBLE_PREFIX = "anonymous-moe-open-source-resume-validation-v1"
VISIBLE_JOB_TYPE = "anonymous-moe-project-geometry-validation"
WANDB_ENTITY = "anonymous"
WANDB_PROJECT = "reproduction"


@lru_cache(maxsize=1)
def load_geometry_contract() -> dict[str, Any]:
    contract = yaml.safe_load(_CONTRACT_PATH.read_text(encoding="utf-8"))
    if not isinstance(contract, dict) or int(contract.get("schema_version", -1)) != 1:
        raise ValueError("geometry contract has an unsupported schema")
    required_top = {
        "canonical_identity",
        "file_safe_identity",
        "visible_prefix",
        "wandb",
        "dataset_root",
        "training_manifest",
        "validation_manifest",
        "tokenizer_path",
        "seq_len",
        "precision",
        "validation_seed",
        "runtime_compatibility",
        "geometry",
        "method_contracts",
    }
    missing = required_top.difference(contract)
    if missing:
        raise ValueError(f"geometry contract is missing fields: {sorted(missing)}")
    methods = contract["method_contracts"]
    if not isinstance(methods, dict) or not methods:
        raise ValueError("geometry contract has no selected method contract")
    required_method = {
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
        "router_row_selector",
    }
    for method, record in methods.items():
        if not isinstance(record, Mapping):
            raise ValueError(f"geometry method contract is not a mapping: {method}")
        missing_method = required_method.difference(record)
        if missing_method:
            raise ValueError(
                f"geometry method contract {method} misses {sorted(missing_method)}"
            )
    geometry = contract["geometry"]
    expected_geometry = {
        "world_size": 1,
        "per_gpu_batch_size": 3,
        "validation_shifted_targets": 12285,
        "dispatch_input_rows": 12288,
        "source_sequences": GEOMETRY_SOURCE_SEQUENCES,
        "sample_seed": GEOMETRY_SAMPLE_SEED,
        "sample_tokens": GEOMETRY_SAMPLE_TOKENS,
        "probe_tokens": GEOMETRY_PROBE_TOKENS,
        "category_shuffle_seed": CATEGORY_SHUFFLE_SEED,
    }
    if geometry != expected_geometry:
        raise ValueError("geometry contract does not match the frozen one-batch protocol")
    if contract["wandb"] != {
        "entity": WANDB_ENTITY,
        "project": WANDB_PROJECT,
        "group": VISIBLE_PREFIX,
        "job_type": VISIBLE_JOB_TYPE,
        "mode": "offline",
    }:
        raise ValueError("geometry contract has an invalid offline W&B identity")
    return contract


def resolve_visible_identity(*, method: str, attempt: str) -> dict[str, str]:
    contract = load_geometry_contract()
    if method not in contract["method_contracts"]:
        raise ValueError("unknown geometry method")
    if not str(attempt).isdigit() or int(attempt) <= 0:
        raise ValueError("geometry attempt must be a positive decimal value")
    display_name = (
        f"{VISIBLE_PREFIX}--{method}--4gpu--project-geometry-validation"
        f"--attempt-{int(attempt):02d}"
    )
    if "moe" not in display_name:
        raise AssertionError("geometry visible identity lost the workload family marker")
    return {
        "group": VISIBLE_PREFIX,
        "job_type": VISIBLE_JOB_TYPE,
        "display_name": display_name,
        "artifact_basename": f"{display_name}--manifest.json",
    }


def enforce_runtime_hardware() -> list[str]:
    if torch.cuda.device_count() != 1:
        raise RuntimeError("geometry one-batch contract requires exactly one visible H200")
    names = [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())]
    if any("H200" not in name.upper() for name in names):
        raise RuntimeError("geometry validation requires H200 only")
    return names


def enforce_geometry_config(config: Any, method: str) -> None:
    contract = load_geometry_contract()
    record = contract["method_contracts"].get(method)
    if record is None:
        raise ValueError("geometry method is absent from the canonical contract")
    if not bool(config.validation.only) or not bool(config.validation.enabled):
        raise ValueError("geometry workflow requires validation-only mode")
    if int(os.environ.get("WORLD_SIZE", "0")) != 1:
        raise ValueError("geometry one-batch contract requires WORLD_SIZE=1")
    if str(config.checkpoint.initial_load_path) != selected_checkpoint_path():
        raise ValueError("checkpoint does not match geometry method contract")
    if str(config.model.tokenizer_path) != str(contract["tokenizer_path"]):
        raise ValueError("tokenizer does not match geometry contract")
    if str(config.training.mixed_precision_param) != str(contract["precision"]):
        raise ValueError("precision does not match geometry contract")
    for owner in (config.training, config.validation):
        if str(owner.dataset) != str(contract["dataset_root"]):
            raise ValueError("dataset does not match geometry contract")
        if int(owner.seq_len) != int(contract["seq_len"]):
            raise ValueError("sequence length does not match geometry contract")
    if str(config.training.data_files) != str(contract["training_manifest"]):
        raise ValueError("training manifest does not match geometry contract")
    if str(config.validation.data_files) != str(contract["validation_manifest"]):
        raise ValueError("validation manifest does not match geometry contract")
    if int(config.training.batch_size) != int(contract["geometry"]["per_gpu_batch_size"]):
        raise ValueError("training batch size does not match frozen geometry batch")
    if int(config.validation.batch_size) != int(contract["geometry"]["per_gpu_batch_size"]):
        raise ValueError("validation batch size does not match frozen geometry batch")
    if int(config.validation.tokens) != int(contract["geometry"]["validation_shifted_targets"]):
        raise ValueError("validation shifted-target budget does not match geometry contract")
    if int(config.validation.seed) != int(contract["validation_seed"]):
        raise ValueError("validation seed does not match geometry contract")
    if os.environ.get("WANDB_MODE") != "offline":
        raise RuntimeError("geometry workflow requires WANDB_MODE=offline")
    if os.environ.get("WANDB_GROUP") != VISIBLE_PREFIX:
        raise RuntimeError("geometry workflow requires canonical W&B group")
    if os.environ.get("WANDB_JOB_TYPE") != VISIBLE_JOB_TYPE:
        raise RuntimeError("geometry workflow requires canonical W&B job type")
    if not os.environ.get("WANDB_NAME", "").startswith(VISIBLE_PREFIX):
        raise RuntimeError("geometry workflow requires canonical visible W&B name")
    if not os.environ.get("METRIC_OUTPUT_ROOT"):
        raise RuntimeError("geometry workflow requires METRIC_OUTPUT_ROOT")


def _select_trainer(method: str) -> tuple[Any, Callable[[], None]]:
    family = str(load_geometry_contract()["method_contracts"][method]["family"])
    base = importlib.import_module("flame.train_formal_v3")
    if family == "paper_aligned":
        importlib.import_module("flame.train_formal_v3_aux_loss_paper_aligned")
    return base, lambda: None


def _write_tensors_atomic(path: Path, value: Mapping[str, torch.Tensor]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent, delete=False
    ) as handle:
        temporary = Path(handle.name)
    try:
        torch.save(dict(value), temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    stored = torch.load(path, map_location="cpu", weights_only=True)
    if set(stored) != set(value):
        raise RuntimeError("raw geometry tensor artifact did not round-trip")
    return str(path)


def _is_actual_top2(observation: DispatchObservation, *, top_k: int) -> bool:
    if observation.layer is None or observation.token_indices is None:
        return False
    token_indices = torch.as_tensor(observation.token_indices)
    expert_indices = torch.as_tensor(observation.expert_indices)
    if expert_indices.numel() == 0 or expert_indices.numel() % top_k:
        return False
    rows = token_indices.reshape(-1, top_k)
    return bool(torch.all(rows.eq(rows[:, :1])).item())


def _flatten_provenance(provenance: Mapping[str, Any]) -> dict[str, Any]:
    categories = [str(value) for sequence in provenance["category"] for value in sequence]
    tokens = [int(value) for sequence in provenance["token_id"] for value in sequence]
    sequence_ids = [
        int(sequence_id)
        for sequence_id, sequence in zip(
            provenance["global_sequence_id"], provenance["token_id"], strict=True
        )
        for _ in sequence
    ]
    positions = [
        position
        for sequence in provenance["token_id"]
        for position in range(len(sequence))
    ]
    identities = [
        f"{sequence}:{position}:{token}"
        for sequence, position, token in zip(sequence_ids, positions, tokens, strict=True)
    ]
    if len(identities) != len(set(identities)):
        raise RuntimeError("D003 provenance generated duplicate token identities")
    return {
        "categories": categories,
        "identities": identities,
        "token_sequences": provenance["token_id"],
        "sequence_ids": provenance["global_sequence_id"],
    }


def _first_local_sequences_geometry_sample_rows(
    *, token_sequences: list[Any], sequence_ids: list[Any], sequence_length: int
) -> tuple[list[str], torch.Tensor]:
    """Select the frozen geometry sample from this rank's first three sequences."""
    local_sequences = token_sequences[:GEOMETRY_SOURCE_SEQUENCES]
    actual_ids = [int(value) for value in sequence_ids[:GEOMETRY_SOURCE_SEQUENCES]]
    identities, rows = local_geometry_sample_rows(
        token_sequences=local_sequences,
        sequence_ids=list(range(len(local_sequences))),
        sequence_length=sequence_length,
    )
    identities = [
        f"{actual_ids[int(identity.split(':', 1)[0])]}:{identity.split(':', 1)[1]}"
        for identity in identities
    ]
    return identities, rows


def _collect_router_rows(
    *,
    model_parts: Iterable[Any],
    method_record: Mapping[str, Any],
    expected_layers: Iterable[str],
) -> dict[str, Mapping[str, Any]]:
    expected = {str(layer) for layer in expected_layers}
    selector = str(method_record["router_row_selector"])
    if selector == "NOT_APPLICABLE":
        owner = str(method_record.get("selector_owner", "")).strip()
        result = router_row_not_applicable(selector_owner=owner)
        return {layer: result for layer in expected}
    if selector != "module.moe.router.weight":
        raise RuntimeError("geometry contract has an unknown learned-row selector")
    rows: dict[str, Mapping[str, Any]] = {}
    for part in model_parts:
        for module in part.modules():
            layer = getattr(module, "layer_idx", None)
            if not isinstance(layer, int):
                continue
            key = str(layer)
            if key not in expected or key in rows:
                continue
            weight = getattr(getattr(getattr(module, "moe", None), "router", None), "weight", None)
            if not isinstance(weight, torch.Tensor):
                raise RuntimeError(f"MoE layer {layer} has no learned router weight")
            value = weight.detach()
            full_tensor = getattr(value, "full_tensor", None)
            if callable(full_tensor):
                value = full_tensor()
            rows[key] = router_row_geometry(value)
    if set(rows) != expected:
        raise RuntimeError(
            f"learned-router layer coverage mismatch missing={sorted(expected - set(rows), key=int)}"
        )
    return rows


class GeometryAtlasWandBLogger:
    """One offline geometry completion record; no broad validation catalog."""

    _REQUIRED = frozenset(
        {"val/geometric_atlas/complete", "val/geometric_atlas/dispatch_calls"}
    )

    def __init__(self, log_dir: str, job_config: Any, tag: str | None = None) -> None:
        import wandb

        del log_dir
        self.wandb = wandb
        self.tag = tag
        self.output_dir = Path(os.environ["METRIC_OUTPUT_ROOT"]) / os.environ["WANDB_NAME"]
        local_dir = self.output_dir / "wandb"
        local_dir.mkdir(parents=True, exist_ok=False)
        run = wandb.init(
            entity=os.environ["WANDB_ENTITY"],
            project=os.environ["WANDB_PROJECT"],
            id=os.environ["WANDB_RUN_ID"],
            name=os.environ["WANDB_NAME"],
            group=os.environ["WANDB_GROUP"],
            job_type=os.environ["WANDB_JOB_TYPE"],
            dir=str(local_dir),
            config=(dict(job_config) if isinstance(job_config, Mapping) else job_config.to_dict()),
            mode="offline",
            resume="never",
        )
        if run is None or str(run.id) != os.environ["WANDB_RUN_ID"]:
            raise RuntimeError("geometry offline W&B service identity readback failed")
        self.run = run
        self.records = 0
        self.closed = False

    def log(self, metrics: Mapping[str, Any], step: int) -> None:
        values = {
            key: value
            for key, value in metrics.items()
            if key in self._REQUIRED and isinstance(value, (int, float)) and not isinstance(value, bool)
        }
        if set(values) != self._REQUIRED or int(values["val/geometric_atlas/complete"]) != 1:
            raise RuntimeError("geometry W&B record is missing required completion fields")
        self.records += 1
        if self.records != 1:
            raise RuntimeError("geometry W&B must receive exactly one validation record")
        self.wandb.log(values, step=int(step))

    def close(self) -> None:
        if self.closed:
            return
        try:
            required = (
                self.output_dir / "geometry-global.json",
                self.output_dir / "geometry-samples.pt",
                self.output_dir / selected_manifest_basename(),
            )
            if self.records != 1 or any(not path.is_file() for path in required):
                raise RuntimeError("geometry offline W&B close is missing its compact artifacts")
        finally:
            self.wandb.finish()
            self.closed = True


def _install_offline_guard(base: Any) -> Callable[[], None]:
    original_prepare = base._prepare_formal_v3_wandb_contract
    original_require = base._require_formal_v3_wandb_logger
    original_logger = base.titan_metrics.WandBLogger
    original_close = base.titan_metrics.MetricsProcessor.close

    def prepare(job_config: Any) -> None:
        contract = load_geometry_contract()
        if not bool(job_config.metrics.enable_wandb):
            raise RuntimeError("geometry workflow requires W&B offline bundle")
        if os.environ.get("WANDB_MODE") != "offline":
            raise RuntimeError("geometry W&B must remain offline")
        if os.environ.get("WANDB_GROUP") != contract["wandb"]["group"]:
            raise RuntimeError("geometry W&B group differs from contract")
        if os.environ.get("WANDB_JOB_TYPE") != contract["wandb"]["job_type"]:
            raise RuntimeError("geometry W&B job type differs from contract")
        base.titan_metrics.WandBLogger = GeometryAtlasWandBLogger

    def require(metric_processor: Any, job_config: Any, parallel_dims: Any) -> None:
        if not bool(job_config.metrics.enable_wandb):
            raise RuntimeError("geometry workflow requires W&B offline bundle")
        should_log = bool(getattr(job_config.metrics, "save_for_all_ranks", False)) or (
            torch.distributed.get_rank()
            == base.titan_metrics._get_metrics_rank(parallel_dims, job_config)
        )
        if should_log and not isinstance(metric_processor.logger, GeometryAtlasWandBLogger):
            raise RuntimeError("geometry offline W&B logger initialization failed closed")

    base._prepare_formal_v3_wandb_contract = prepare
    base._require_formal_v3_wandb_logger = require

    def close_with_geometry_outcome(metric_processor: Any) -> Any:
        return run_distributed_phase(
            phase_id="GEOMETRY_WANDB_CLOSE",
            local_work=lambda: original_close(metric_processor),
        )

    base.titan_metrics.MetricsProcessor.close = close_with_geometry_outcome

    def restore() -> None:
        base._prepare_formal_v3_wandb_contract = original_prepare
        base._require_formal_v3_wandb_logger = original_require
        base.titan_metrics.WandBLogger = original_logger
        base.titan_metrics.MetricsProcessor.close = original_close

    return restore


def _install_geometry_validation(base: Any, config: Any, method: str) -> Callable[[], None]:
    original = base.run_validation
    contract = load_geometry_contract()
    method_record = contract["method_contracts"][method]
    active_layer: ContextVar[int | None] = ContextVar("geometry_active_layer", default=None)
    active_assignments: ContextVar[torch.Tensor | None] = ContextVar(
        "geometry_validation_assignment_counts", default=None
    )

    @wraps(original)
    def wrapped(**kwargs: Any) -> None:
        combined_validation = os.environ.get("ANONYMOUS_MOE_COMBINED_VALIDATION") == "1"
        runtime_rank = (
            torch.distributed.get_rank()
            if torch.distributed.is_available() and torch.distributed.is_initialized()
            else 0
        )
        runtime_world_size = (
            torch.distributed.get_world_size()
            if torch.distributed.is_available() and torch.distributed.is_initialized()
            else 1
        )
        collect_geometry = not combined_validation or runtime_rank == 0
        model_parts = kwargs["model_parts"]
        model_config = model_parts[0].config
        num_experts = int(model_config.num_experts)
        top_k = int(model_config.num_experts_per_tok)
        first_moe = int(getattr(model_config, "num_dense_layers", 0))
        expected_layers = tuple(
            str(layer) for layer in range(first_moe, int(model_config.num_hidden_layers))
        )
        if len(expected_layers) != 16:
            raise RuntimeError("geometry contract requires exactly sixteen MoE layers")
        if top_k != 2 or num_experts != 32:
            raise RuntimeError("geometry contract requires 32 experts with Top-2")
        hooks: list[Any] = []
        layer_tokens: dict[int, list[Any]] = {}
        assignment_tokens: list[Any] = []
        observer_errors: list[BaseException] = []
        accumulator: GeometryAccumulator | None = None
        shared_sample: tuple[list[str], torch.Tensor] | None = None
        shared_sample_source: Any = None
        dispatch_calls = 0
        geometry_finished = False
        artifact_written = False
        old_aux_bridge = (
            OldAuxRoutingMomentBridge(num_experts=num_experts)
            if method_record["family"] == "formal_v1"
            else None
        )

        def add_hook(factory: Callable[[], Any]) -> None:
            hooks.append(factory())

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

        def current_sample() -> tuple[list[str], torch.Tensor] | None:
            nonlocal shared_sample, shared_sample_source, geometry_finished
            if not collect_geometry or geometry_finished:
                return None
            provenance = current_batch_provenance()
            if provenance is None:
                return None
            if shared_sample is not None and provenance is not shared_sample_source:
                geometry_finished = True
                return None
            if shared_sample is None:
                sample_builder = (
                    _first_local_sequences_geometry_sample_rows
                    if combined_validation
                    else local_geometry_sample_rows
                )
                identities, rows = sample_builder(
                    token_sequences=provenance["token_id"],
                    sequence_ids=provenance["global_sequence_id"],
                    sequence_length=int(config.validation.seq_len),
                )
                shared_sample = (identities, rows)
                shared_sample_source = provenance
            return shared_sample

        def consume(observation: DispatchObservation) -> None:
            nonlocal accumulator, dispatch_calls, geometry_finished
            if not collect_geometry or geometry_finished:
                return
            if not _is_actual_top2(observation, top_k=top_k):
                return
            if observation.router_inputs is None:
                raise RuntimeError("authoritative geometry dispatch has no router inputs")
            provenance = current_batch_provenance()
            if provenance is None:
                raise RuntimeError("authoritative geometry dispatch has no D003 provenance")
            sample = current_sample()
            if sample is None:
                if combined_validation:
                    geometry_finished = True
                    return
                raise RuntimeError("geometry sample is unavailable during actual dispatch")
            sample_ids, _ = sample
            full = _flatten_provenance(provenance)
            token_rows = torch.as_tensor(observation.token_indices).reshape(-1, top_k)[:, 0]
            routes = torch.as_tensor(observation.expert_indices).reshape(-1, top_k)
            gains = torch.as_tensor(observation.router_scores).reshape(-1, top_k)
            if token_rows.numel() != routes.shape[0] or routes.shape != gains.shape:
                raise RuntimeError("actual dispatch shape changed before geometry observation")
            index_rows = token_rows.detach().to("cpu", torch.int64).tolist()
            if index_rows and max(index_rows) >= len(full["identities"]):
                raise RuntimeError("actual dispatch token index exceeds D003 provenance")
            identities = [full["identities"][index] for index in index_rows]
            categories = [full["categories"][index] for index in index_rows]
            row_by_identity = {identity: row for row, identity in enumerate(identities)}
            if len(row_by_identity) != len(identities):
                raise RuntimeError("actual dispatch repeated a D003 token identity")
            if any(identity not in row_by_identity for identity in sample_ids):
                raise RuntimeError("canonical geometry sample identity is absent from actual dispatch")
            sample_rows = torch.tensor(
                [row_by_identity[identity] for identity in sample_ids], dtype=torch.int64
            )
            routed_hidden = torch.as_tensor(observation.router_inputs).index_select(
                0, token_rows.to(torch.as_tensor(observation.router_inputs).device, torch.int64)
            )
            if accumulator is None:
                accumulator = GeometryAccumulator(
                    num_experts=num_experts,
                    expected_sample_identities=sample_ids,
                )
            accumulator.update(
                layer=int(observation.layer),
                router_inputs=routed_hidden,
                actual_top2=routes,
                token_identities=identities,
                categories=categories,
                sample_identities=sample_ids,
                sample_rows=sample_rows,
            )
            if old_aux_bridge is not None:
                if observation.base_scores is None:
                    raise RuntimeError("Formal V1 actual fused route has no full scores")
                old_aux_bridge.update(layer=int(observation.layer), scores=observation.base_scores)
                assignment_table = active_assignments.get()
                if assignment_table is None:
                    raise RuntimeError("Formal V1 validation assignment table is unavailable")
                bridge_validation_assignment_counts(
                    table=assignment_table,
                    layer=int(observation.layer),
                    expert_indices=torch.as_tensor(observation.expert_indices),
                    num_experts=num_experts,
                )
            dispatch_calls += 1

        def layer_before(module: Any, _args: tuple[Any, ...]) -> None:
            layer_tokens.setdefault(id(module), []).append(active_layer.set(int(module.layer_idx)))

        def layer_after(module: Any, _args: tuple[Any, ...], _output: Any) -> None:
            tokens = layer_tokens.get(id(module), [])
            if tokens:
                active_layer.reset(tokens.pop())

        def capture_assignment(
            _module: Any, args: tuple[Any, ...], hook_kwargs: dict[str, Any]
        ) -> tuple[tuple[Any, ...], dict[str, Any]]:
            if old_aux_bridge is not None:
                old_aux_bridge.reset()
            assignment_tokens.append(active_assignments.set(hook_kwargs.get("validation_assignment_counts")))
            return args, hook_kwargs

        def clear_assignment(
            _module: Any, _args: tuple[Any, ...], _kwargs: dict[str, Any], _output: Any
        ) -> None:
            if assignment_tokens:
                active_assignments.reset(assignment_tokens.pop())

        class MetricLoggerProxy:
            def __getattr__(self, name: str) -> Any:
                return getattr(kwargs["metric_logger"], name)

            def log(self, *args: Any, **log_kwargs: Any) -> Any:
                nonlocal artifact_written
                if artifact_written:
                    raise RuntimeError("geometry validation attempted a second logger write")
                if observer_errors:
                    first = observer_errors[0]
                    raise RuntimeError(f"geometry observer failed: {type(first).__name__}: {first}") from first
                if collect_geometry and accumulator is None:
                    raise RuntimeError("geometry validation observed no actual dispatch")
                router_rows = _collect_router_rows(
                    model_parts=model_parts,
                    method_record=method_record,
                    expected_layers=expected_layers,
                )
                local_payload = (
                    {
                        "geometry": accumulator.finalize(),
                        "dispatch_calls": dispatch_calls,
                    }
                    if collect_geometry and accumulator is not None
                    else None
                )
                rank_payloads = gather_phase_payloads_to_root(
                    phase_id="GEOMETRY_GATHER", payload=local_payload
                )

                def merge_write() -> dict[str, Any]:
                    assert rank_payloads is not None
                    geometry_payloads = [payload for payload in rank_payloads if payload is not None]
                    merged, raw_payload = merge_rank_geometry(
                        [payload["geometry"] for payload in geometry_payloads],
                        expected_layers=expected_layers,
                    )
                    attach_router_row_geometry(
                        merged,
                        records_per_layer=router_rows,
                    )
                    checkpoint = Path(config.checkpoint.initial_load_path)
                    after = checkpoint_preflight_inventory(checkpoint)
                    before = getattr(config, "_geometry_checkpoint_inventory_before", None)
                    if before != after:
                        raise RuntimeError("read-only checkpoint inventory changed during geometry validation")
                    output_dir = Path(os.environ["METRIC_OUTPUT_ROOT"]) / os.environ["WANDB_NAME"]
                    raw_path = _write_tensors_atomic(output_dir / "geometry-samples.pt", raw_payload)
                    merged["method"] = method
                    merged["canonical_identity"] = contract["canonical_identity"]
                    merged["validation"] = {
                        "actual_dispatch_calls": sum(int(payload["dispatch_calls"]) for payload in geometry_payloads),
                        "read_only_checkpoint_inventory_before": before,
                        "read_only_checkpoint_inventory_after": after,
                        "wandb_mode": "offline",
                    }
                    global_path = write_json_artifact_atomic(
                        output_dir / "geometry-global.json", merged
                    )
                    manifest = {
                        "schema_version": GEOMETRY_SCHEMA_VERSION,
                        "canonical_identity": contract["canonical_identity"],
                        "method": method,
                        "display_name": os.environ["WANDB_NAME"],
                        "job_type": os.environ["WANDB_JOB_TYPE"],
                        "checkpoint": {
                            "path": str(checkpoint),
                            "read_only": True,
                            "inventory_before": before,
                            "inventory_after": after,
                        },
                        "dataset": {
                            "root": contract["dataset_root"],
                            "manifest": contract["validation_manifest"],
                            "sequence_length": contract["seq_len"],
                            "geometry_sample_input_rows": contract["geometry"]["dispatch_input_rows"],
                        },
                        "runtime": {
                            "world_size": runtime_world_size,
                            "per_gpu_batch_size": int(config.validation.batch_size),
                            "global_batch_size": runtime_world_size
                            * int(config.validation.batch_size),
                            "validation_target_tokens": int(config.validation.tokens),
                        },
                        "geometry": {
                            "sample_tokens": GEOMETRY_SAMPLE_TOKENS,
                            "probe_tokens": GEOMETRY_PROBE_TOKENS,
                            "sample_seed": GEOMETRY_SAMPLE_SEED,
                            "category_shuffle_seed": CATEGORY_SHUFFLE_SEED,
                            "layers": list(expected_layers),
                        },
                        "offline_wandb": {
                            "mode": "offline",
                            "group": os.environ["WANDB_GROUP"],
                            "run_id": os.environ.get("WANDB_RUN_ID"),
                        },
                        "artifacts": {
                            "global": global_path,
                            "raw_samples": raw_path,
                        },
                    }
                    geometry_manifest = os.environ.get(
                        "FORMAL_V3_GEOMETRIC_ATLAS_MANIFEST_BASENAME",
                        selected_manifest_basename(),
                    )
                    manifest_path = write_json_artifact_atomic(
                        output_dir / geometry_manifest, manifest
                    )
                    return {
                        "global_path": global_path,
                        "manifest_path": manifest_path,
                        "dispatch_calls": sum(int(payload["dispatch_calls"]) for payload in geometry_payloads),
                    }

                result = run_distributed_phase(
                    phase_id="GEOMETRY_MERGE_WRITE",
                    local_work=merge_write,
                    root_only=True,
                    broadcast_payload=True,
                )
                artifact_written = True
                extra = log_kwargs.setdefault("extra_metrics", {})
                extra.update(
                    {
                        "val/geometric_atlas/complete": 1,
                        "val/geometric_atlas/dispatch_calls": int(result["dispatch_calls"]),
                    }
                )
                return kwargs["metric_logger"].log(*args, **log_kwargs)

        descriptor = type(
            "GeometryObserverDescriptor",
            (),
            {
                "score_extractor": method_record["score_extractor"],
                "score_representation": method_record["score_representation"],
            },
        )()
        route_owner = importlib.import_module(str(method_record["route_module"]))
        dispatch_owner = importlib.import_module(str(method_record["dispatch_module"]))
        score_extractor = build_route_score_extractor(descriptor)
        for part in model_parts:
            for module in part.modules():
                if isinstance(getattr(module, "layer_idx", None), int):
                    add_hook(lambda module=module: module.register_forward_pre_hook(layer_before))
                    add_hook(
                        lambda module=module: module.register_forward_hook(layer_after, always_call=True)
                    )
            inner = getattr(part, "model", None)
            if inner is not None:
                add_hook(
                    lambda inner=inner: inner.register_forward_pre_hook(
                        capture_assignment, with_kwargs=True
                    )
                )
                add_hook(
                    lambda inner=inner: inner.register_forward_hook(
                        clear_assignment, with_kwargs=True, always_call=True
                    )
                )
        restore_old_aux = (
            install_old_aux_routing_moment_bridge(model_parts[0], old_aux_bridge)
            if old_aux_bridge is not None
            else lambda: None
        )
        try:
            with ExitStack() as stack:
                stack.callback(cleanup_hooks)
                stack.callback(restore_old_aux)
                stack.enter_context(historical_centroid_diagnostic_fp32(route_owner))
                if str(method_record["family"]) == "formal_v1":
                    stack.enter_context(formal_v1_frozen_probe_cursor_adapter(model_parts[0]))
                stack.enter_context(
                    nullcontext()
                    if combined_validation
                    else validation_dataloader_adapter(base, config)
                )
                stack.enter_context(
                    observe_typed_route_and_dispatch(
                        route_owner=route_owner,
                        route_attribute=str(method_record["route_attribute"]),
                        dispatch_owner=dispatch_owner,
                        dispatch_attribute=str(method_record["dispatch_attribute"]),
                        dispatch_kind=str(method_record["dispatch_kind"]),
                        layer_getter=active_layer.get,
                        score_extractor=score_extractor,
                        on_observation=consume,
                        on_error=observer_errors.append,
                    )
                )
                original(**{**kwargs, "metric_logger": MetricLoggerProxy()})
        finally:
            while assignment_tokens:
                active_assignments.reset(assignment_tokens.pop())
            active_layer.set(None)

    base.run_validation = wrapped

    def restore() -> None:
        base.run_validation = original

    return restore


def main() -> None:
    method = os.environ.get("FORMAL_V3_GEOMETRIC_ATLAS_METHOD", "").strip()
    if not method:
        raise SystemExit("FORMAL_V3_GEOMETRIC_ATLAS_METHOD is required")
    base, restore_train_spec = _select_trainer(method)
    restorers: list[Callable[[], None]] = [restore_train_spec]
    try:
        base.init_logger()
        config = base.JobConfig()
        config.parse_args()
        enforce_geometry_config(config, method)
        enforce_runtime_hardware()
        checkpoint = Path(config.checkpoint.initial_load_path)
        if not validate_checkpoint_complete(checkpoint):
            raise RuntimeError("geometry checkpoint failed completeness validation")
        config._geometry_checkpoint_inventory_before = checkpoint_preflight_inventory(checkpoint)
        restorers.append(_install_offline_guard(base))
        restorers.append(install_validation_only_builders(base, config))
        restorers.append(install_read_only_checkpoint_manager(base))
        restorers.append(_install_geometry_validation(base, config, method))
        base.main(config)
    finally:
        for restore in reversed(restorers):
            restore()
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
