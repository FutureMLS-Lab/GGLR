"""Observation-only contracts for the Formal V3 checkpoint metric suite.

Direct module execution runs only the shared frozen-checkpoint WikiText PPL CLI.
"""

from __future__ import annotations

import math
import json
import multiprocessing
import os
import random
import re
import sqlite3
import tempfile
import queue
import threading
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from enum import Enum
from functools import wraps
from inspect import signature
from typing import Any, Callable, Iterable, Iterator, Mapping, MutableSequence
from pathlib import Path

import torch


REQUIRED_NUMERIC_RECORD_FIELDS = frozenset(
    {
        "schema_version",
        "metric_name",
        "axes",
        "shape",
        "dtype",
        "unit",
        "denominator",
        "applicability",
        "population_type",
        "population_identity",
        "population_identity",
        "data_identity",
        "checkpoint_identity",
        "evaluator_identity",
    }
)

COMPARISON_FIELDS = (
    "dataset_manifest_path",
    "dataset_manifest_files",
    "tokenizer_path",
    "tokenizer_configuration",
    "seq_len",
    "precision",
    "population_identity",
    "probe_identities",
    "schema_identity",
    "evaluator_identity",
    "reduction_identity",
    "hardware_class",
    "runtime_compatibility",
)

NUMERIC_ARTIFACT_SCHEMA_VERSION = 2
EXACT_GLOBAL_REDUCTION_IDENTITY = "sum_sufficient_statistics_then_derive_v1"
SUITE_WANDB_ENTITY = "anonymous"
SUITE_WANDB_PROJECT = "reproduction"

NUMERIC_METRIC_AXES_SCHEMA: tuple[tuple[str, tuple[str, ...]], ...] = (
    (r"^(?:topk_pair_counts_per_layer|topk_pair_frequency_per_layer)/[^/]+$", ("expert_row", "expert_column")),
    (r"^topk_pair_metrics_per_layer/[^/]+/jaccard$", ("expert_row", "expert_column")),
    (r"^(?:output_similarity_(?:sufficient_statistics|metrics)_per_layer)/[^/]+/(?:cosine_sum_matrix|cosine_matrix)$", ("expert_row", "expert_column")),
    (r"^(?:centroid_geometry_per_layer/[^/]+/pairwise_cosine_matrix_active_experts|checkpoint_diagnostics/[^/]+/(?:functional_router|geometric_direction(?:/matrix_diagnostics)?|side_state_centroids/matrix_diagnostics)/pairwise_cosine_matrix)$", ("expert_row", "expert_column")),
    (r"^(?:centroid_sufficient_statistics_per_layer/[^/]+/unit_hidden_sum_per_expert|centroid_geometry_per_layer/[^/]+/centroids|checkpoint_diagnostics/[^/]+/functional_router/rows|output_similarity_sufficient_statistics_per_layer/[^/]+/output_feature_(?:sum|sq_sum)_per_expert)$", ("expert", "hidden_feature")),
    (r"^reconstruction_sample_per_layer/[^/]+/router_inputs$", ("sample_token", "hidden_feature")),
    (r"^reconstruction_sample_per_layer/[^/]+/actual_indices$", ("sample_token", "top_k_slot")),
    (r"^output_similarity_metrics_per_layer/[^/]+/output_norm_quantiles_per_expert$", ("expert", "quantile")),
    (r"^output_similarity_metrics_per_layer/[^/]+/raw_output_covariance_singular_values_per_expert$", ("expert", "covariance_singular_value_index")),
    (r"^output_similarity_metrics_per_layer/[^/]+/output_norm_quantile_percents$", ("quantile",)),
    (r"^route_signature_sample/layer_order$", ("layer",)),
    (r"^prediction_sufficient_statistics/(?:token_nll_histogram|sequence_nll_histogram)/edges$", ("histogram_edge",)),
    (r"^prediction_sufficient_statistics/(?:token_nll_histogram|sequence_nll_histogram)/counts$", ("histogram_bin",)),
    (r"^prediction_sufficient_statistics/ece_edges$", ("calibration_edge",)),
    (r"^prediction_sufficient_statistics/ece_(?:count|confidence_sum|correct_count)$", ("calibration_bin",)),
    (r"^routing_sufficient_statistics_per_layer/[^/]+/histograms/[^/]+/counts$", ("histogram_bin",)),
    (r"^(?:output_similarity_metrics_per_layer/[^/]+/output_similarity_matrix_rank|checkpoint_diagnostics/[^/]+/(?:functional_router|geometric_direction/matrix_diagnostics|side_state_centroids/matrix_diagnostics))/singular_values$", ("singular_value_index",)),
    (r"^(?:expert_counts_per_layer|gain_sum_per_layer_expert)/[^/]+$", ("expert",)),
    (r"^(?:document_counts_per_layer|sequence_counts_per_layer)/[^/]+/[^/]+$", ("expert",)),
    (r"^window_counts_per_layer/[^/]+/[^/]+$", ("window", "expert")),
    (r"^(?:category_counts_per_layer|control_counts_per_layer)/[^/]+/.+$", ("expert",)),
    (r"^(?:category_metrics_per_layer|control_metrics_per_layer)/[^/]+/.+/expert_distribution$", ("expert",)),
    (r"^(?:execution_capacity_per_layer|routing_sufficient_statistics_per_layer|routing_metrics_per_layer|centroid_sufficient_statistics_per_layer|centroid_geometry_per_layer|functional_alignment_per_layer)/[^/]+/(?:.*per_expert|assignment_counts|unbiased_shadow_counts|unbiased_shadow_load/expert_counts)$", ("expert",)),
    (r"^window_load_metrics_per_layer/[^/]+/[^/]+/(?:hot_expert_fraction|hot_threshold_persistence_per_expert/[^/]+)$", ("expert",)),
    (r"^output_similarity_(?:sufficient_statistics|metrics)_per_layer/[^/]+/(?:output_norm_(?:sum|sq_sum|mean|std)_per_expert|output_feature_variance_mean_per_expert|raw_output_covariance_(?:numerical|effective|stable)_rank_per_expert|centered_output_mean_max_abs_per_expert)$", ("expert",)),
    (r"^checkpoint_diagnostics/[^/]+/(?:bias_distribution/values|(?:functional_router|geometric_direction(?:/matrix_diagnostics)?|side_state_centroids/matrix_diagnostics)/row_norms)$", ("expert",)),
)


def resolve_numeric_metric_axes(metric_name: str, shape: Iterable[int]) -> list[str]:
    shape = tuple(int(value) for value in shape)
    if not shape:
        return []
    matches = [
        axes
        for pattern, axes in NUMERIC_METRIC_AXES_SCHEMA
        if len(axes) == len(shape) and re.fullmatch(pattern, metric_name)
    ]
    if len(matches) != 1:
        raise ValueError(
            f"numeric metric path must have exactly one declared axes schema: {metric_name}"
        )
    axes = list(matches[0])
    if len(axes) != len(shape):
        raise ValueError(f"numeric metric axes rank differs from data: {metric_name}")
    return axes

SUITE_VISIBLE_IDENTITY = "anonymous-moe-formal-v3-checkpoint-metric-suite"
SUITE_WANDB_JOB_TYPES = {
    "validation-smoke": "anonymous-moe-validation-smoke",
    "validation-full": "anonymous-moe-validation-full",
}
SUITE_MANIFEST_BASENAME = "anonymous-moe-metrics-manifest.json"
_FORBIDDEN_VISIBLE_IDENTITY_PARTS = ("private", "internal")
_VALIDATED_LOCAL = "VALIDATED_LOCAL"
_VALIDATED_GLOBAL = "VALIDATED_GLOBAL"


class ProducerScope(str, Enum):
    FULL_LOCAL = "FULL_LOCAL"
    GLOBAL_SPARSE_SAMPLE = "GLOBAL_SPARSE_SAMPLE"
    REPLICATED_STATE = "REPLICATED_STATE"


PRODUCER_SCOPES = {
    "dispatch": ProducerScope.FULL_LOCAL,
    "routing": ProducerScope.FULL_LOCAL,
    "centroid": ProducerScope.FULL_LOCAL,
    "category": ProducerScope.FULL_LOCAL,
    "document": ProducerScope.FULL_LOCAL,
    "controls": ProducerScope.FULL_LOCAL,
    "prediction": ProducerScope.GLOBAL_SPARSE_SAMPLE,
    "pes": ProducerScope.GLOBAL_SPARSE_SAMPLE,
    "route_signature": ProducerScope.GLOBAL_SPARSE_SAMPLE,
    "reconstruction": ProducerScope.GLOBAL_SPARSE_SAMPLE,
    "checkpoint_diagnostics": ProducerScope.REPLICATED_STATE,
}


def validate_scoped_layer_contract(
    *,
    scope: str | ProducerScope,
    observed_layers: Iterable[str],
    expected_layers: Iterable[str],
    local_denominator: int,
) -> None:
    resolved = ProducerScope(scope)
    observed = set(map(str, observed_layers))
    expected = set(map(str, expected_layers))
    denominator = int(local_denominator)
    if denominator < 0:
        raise ValueError("local producer denominator must be nonnegative")
    if resolved is ProducerScope.REPLICATED_STATE:
        if denominator <= 0 or observed != expected:
            raise ValueError("replicated state must contain every canonical layer")
        return
    if denominator == 0:
        if observed:
            raise ValueError("empty local producer contribution must have no layer records")
        return
    if observed != expected:
        raise ValueError("nonempty local producer contribution must contain every canonical layer")


def validate_population_store_contract(
    *,
    store: Mapping[str, Any],
    expected_layers: Iterable[str],
    routed_tokens_per_layer: Mapping[str, int],
    top_k_per_layer: Mapping[str, int],
) -> None:
    """Validate the rank-local SQLite owner for spilled population metrics."""
    if store.get("backend") != "sqlite3":
        raise ValueError("population store backend must be sqlite3")
    path = Path(str(store.get("path", "")))
    if not path.is_file():
        raise ValueError("population store path is not a file")
    expected = set(map(str, expected_layers))
    if not expected:
        raise ValueError("population store requires canonical layers")
    with sqlite3.connect(path) as connection:
        for table in (
            "documents",
            "document_categories",
            "sequence_tokens",
            "sequence_counts",
            "lexical_counts",
        ):
            observed = {
                str(row[0])
                for row in connection.execute(f"SELECT DISTINCT layer FROM {table}")
            }
            if observed != expected:
                raise ValueError(
                    f"population store {table} must contain every canonical layer"
                )
        missing_category = connection.execute(
            """
            SELECT layer, document_id FROM documents
            EXCEPT
            SELECT layer, document_id FROM document_categories
            LIMIT 1
            """
        ).fetchone()
        extra_category = connection.execute(
            """
            SELECT layer, document_id FROM document_categories
            EXCEPT
            SELECT layer, document_id FROM documents
            LIMIT 1
            """
        ).fetchone()
        if missing_category is not None or extra_category is not None:
            raise ValueError("population store document/category identities differ")
        for layer in sorted(expected, key=int):
            routed_tokens = int(routed_tokens_per_layer[layer])
            top_k = int(top_k_per_layer[layer])
            if routed_tokens <= 0 or top_k <= 0:
                raise ValueError("population store layer denominator must be positive")
            sequence_mismatch = connection.execute(
                """
                SELECT tokens.sequence_id
                FROM sequence_tokens AS tokens
                LEFT JOIN (
                    SELECT layer, sequence_id, SUM(count) AS assignments
                    FROM sequence_counts GROUP BY layer, sequence_id
                ) AS counts USING(layer, sequence_id)
                WHERE tokens.layer=?
                  AND COALESCE(counts.assignments, 0) != tokens.token_count * ?
                LIMIT 1
                """,
                (int(layer), top_k),
            ).fetchone()
            if sequence_mismatch is not None:
                raise ValueError(
                    f"population store sequence assignments do not conserve Top-K for layer {layer}"
                )
            document_assignments = int(
                connection.execute(
                    "SELECT COALESCE(SUM(count), 0) FROM documents WHERE layer=?",
                    (int(layer),),
                ).fetchone()[0]
            )
            sequence_tokens = int(
                connection.execute(
                    "SELECT COALESCE(SUM(token_count), 0) FROM sequence_tokens WHERE layer=?",
                    (int(layer),),
                ).fetchone()[0]
            )
            sequence_assignments = int(
                connection.execute(
                    "SELECT COALESCE(SUM(count), 0) FROM sequence_counts WHERE layer=?",
                    (int(layer),),
                ).fetchone()[0]
            )
            lexical_assignments = int(
                connection.execute(
                    "SELECT COALESCE(SUM(count), 0) FROM lexical_counts WHERE layer=?",
                    (int(layer),),
                ).fetchone()[0]
            )
            expected_assignments = routed_tokens * top_k
            if (
                document_assignments != expected_assignments
                or sequence_tokens != routed_tokens
                or sequence_assignments != expected_assignments
                or lexical_assignments != expected_assignments
            ):
                raise ValueError(
                    f"population store conservation failed for layer {layer}"
                )


def validate_local_artifact_envelope(
    *,
    artifact: Mapping[str, Any],
    expected_layers: Iterable[str],
    required_controls: Iterable[str],
) -> dict[str, Any]:
    """Validate one rank's complete merge input before or after persistence."""
    layers = tuple(map(str, expected_layers))
    controls = set(map(str, required_controls))
    routed_tokens = sum(
        int(value) for value in artifact.get("routed_tokens_per_layer", {}).values()
    )
    full_local_fields = [
        "expert_counts_per_layer",
        "routing_sufficient_statistics_per_layer",
        "centroid_sufficient_statistics_per_layer",
        "category_counts_per_layer",
        "control_counts_per_layer",
    ]
    population_store = artifact.get("population_store")
    if population_store is None:
        full_local_fields.append("document_counts_per_layer")
    for field in full_local_fields:
        validate_scoped_layer_contract(
            scope=ProducerScope.FULL_LOCAL,
            observed_layers=artifact.get(field, {}),
            expected_layers=layers,
            local_denominator=routed_tokens,
        )
    if routed_tokens:
        for layer in layers:
            if set(artifact["control_counts_per_layer"][layer]) != controls:
                raise ValueError(f"rank-local required controls differ for layer {layer}")
    if population_store is not None:
        validate_population_store_contract(
            store=population_store,
            expected_layers=layers,
            routed_tokens_per_layer=artifact["routed_tokens_per_layer"],
            top_k_per_layer=artifact["top_k_per_layer"],
        )
    probe_count = int(
        artifact.get("prediction_sufficient_statistics", {}).get("target_count", 0)
    )
    for field in (
        "output_similarity_sufficient_statistics_per_layer",
        "reconstruction_sample_per_layer",
    ):
        validate_scoped_layer_contract(
            scope=ProducerScope.GLOBAL_SPARSE_SAMPLE,
            observed_layers=artifact.get(field, {}),
            expected_layers=layers,
            local_denominator=probe_count,
        )
    validate_scoped_layer_contract(
        scope=ProducerScope.REPLICATED_STATE,
        observed_layers=artifact.get("checkpoint_diagnostics", {}),
        expected_layers=layers,
        local_denominator=1,
    )
    validated = dict(artifact)
    validated["validation_status"] = _VALIDATED_LOCAL
    return validated


def validate_shared_probe_contract(
    *,
    rank_records: Iterable[Mapping[str, Any]],
    expected_layers: Iterable[str],
    expected_identities: Iterable[str],
    top_k: int,
) -> dict[str, Any]:
    """Validate one sparse global probe across every rank and consumer."""
    records = list(rank_records)
    layers = tuple(map(str, expected_layers))
    layer_set = set(layers)
    expected = list(map(str, expected_identities))
    if not records or not layers or not expected or top_k <= 0:
        raise ValueError("shared probe requires ranks, layers, identities, and positive Top-K")
    if len(expected) != len(set(expected)):
        raise ValueError("canonical shared probe identities must be unique")
    expected_sorted = sorted(expected, key=_canonical_global_probe_identity_key)
    owned_global: list[str] = []
    for rank, record in enumerate(records):
        owned = list(map(str, record.get("owned_identities", [])))
        if len(owned) != len(set(owned)):
            raise ValueError(f"rank {rank} shared probe identities are duplicated")
        for identity in owned:
            _canonical_global_probe_identity_key(identity)
        owned_global.extend(owned)
        prediction = record.get("prediction", {})
        prediction_ids = list(map(str, prediction.get("sample_identities", [])))
        if (
            prediction_ids != owned
            or int(prediction.get("target_count", -1)) != len(owned)
        ):
            raise ValueError(f"rank {rank} prediction sample differs from its owned shard")
        pes = record.get("pes_per_layer", {})
        route = record.get("route_signature", {})
        reconstruction = record.get("reconstruction_per_layer", {})
        pairs = record.get("layer_pairs", {})
        validate_scoped_layer_contract(
            scope=ProducerScope.GLOBAL_SPARSE_SAMPLE,
            observed_layers=pes,
            expected_layers=layers,
            local_denominator=len(owned),
        )
        validate_scoped_layer_contract(
            scope=ProducerScope.GLOBAL_SPARSE_SAMPLE,
            observed_layers=reconstruction,
            expected_layers=layers,
            local_denominator=len(owned),
        )
        expected_pairs = {
            f"{left}->{right}"
            for index, left in enumerate(layers)
            for right in layers[index + 1 :]
        }
        if not owned:
            if route.get("sample_identities", []) or route.get("layer_order", []) or pairs:
                raise ValueError(f"rank {rank} empty probe shard contains sampled records")
            if int(route.get("sample_tokens", -1)) != 0:
                raise ValueError(f"rank {rank} empty route signature has a nonzero count")
            continue
        for layer, value in pes.items():
            if (
                list(value.get("sample_identities", [])) != owned
                or int(value.get("sample_token_count", -1)) != len(owned)
            ):
                raise ValueError(f"rank {rank} PES layer {layer} differs from its owned shard")
        if (
            list(route.get("sample_identities", [])) != owned
            or int(route.get("sample_tokens", -1)) != len(owned)
            or list(map(str, route.get("layer_order", []))) != list(layers)
        ):
            raise ValueError(f"rank {rank} route signature differs from its owned shard")
        if set(pairs) != expected_pairs:
            raise ValueError(f"rank {rank} layer-pair sample is incomplete")
        for name, value in pairs.items():
            if (
                int(value.get("tokens", -1)) != len(owned)
                or int(value.get("assignment_denominator", -1)) != len(owned) * top_k
            ):
                raise ValueError(f"rank {rank} layer-pair denominator is invalid: {name}")
        for layer, value in reconstruction.items():
            if (
                list(value.get("sample_identities", [])) != owned
                or int(value.get("token_count", -1)) != len(owned)
            ):
                raise ValueError(
                    f"rank {rank} reconstruction layer {layer} differs from its owned shard"
                )
    if len(owned_global) != len(set(owned_global)):
        raise ValueError("shared probe identity occurs on multiple ranks")
    if sorted(owned_global, key=_canonical_global_probe_identity_key) != expected_sorted:
        raise ValueError("global shared probe identity union differs from the canonical contract")
    return {
        "status": _VALIDATED_GLOBAL,
        "sample_identities": expected_sorted,
        "sample_count": len(expected_sorted),
        "canonical_layers": list(layers),
    }


def validate_global_artifact_envelope(
    *,
    artifact: Mapping[str, Any],
    expected_layers: Iterable[str],
    expected_rank_count: int,
    rank_artifacts: Iterable[Mapping[str, Any]],
    expected_probe_count: int,
    top_k: int,
    required_controls: Iterable[str],
) -> dict[str, Any]:
    """Own every post-merge layer, sample, and conservation invariant."""
    layers = tuple(map(str, expected_layers))
    if not layers or len(layers) != len(set(layers)):
        raise ValueError("validated global artifact requires unique canonical layers")
    if int(expected_rank_count) <= 0:
        raise ValueError("validated global artifact requires a positive rank count")
    observed_layers = tuple(map(str, artifact.get("canonical_layers", ())))
    if observed_layers != layers:
        raise ValueError("global artifact canonical layer contract differs")
    if int(artifact.get("rank_count", -1)) != int(expected_rank_count):
        raise ValueError("global artifact rank contract differs")
    ranks = list(rank_artifacts)
    if len(ranks) != int(expected_rank_count) or [
        int(record.get("rank", -1)) for record in ranks
    ] != list(range(int(expected_rank_count))):
        raise ValueError("global artifact rank membership is incomplete or unordered")
    if any(record.get("validation_status") != _VALIDATED_LOCAL for record in ranks):
        raise ValueError("global artifact contains an unvalidated local contribution")
    layer_fields = (
        "expert_counts_per_layer",
        "gain_sum_per_layer_expert",
        "topk_pair_counts_per_layer",
        "routed_tokens_per_layer",
        "top_k_per_layer",
        "routing_sufficient_statistics_per_layer",
        "centroid_sufficient_statistics_per_layer",
        "category_counts_per_layer",
        "control_counts_per_layer",
        "output_similarity_sufficient_statistics_per_layer",
    )
    expected_set = set(layers)
    for field in layer_fields:
        if set(map(str, artifact.get(field, {}))) != expected_set:
            raise ValueError(f"global producer missed canonical layers: {field}")
    controls = set(map(str, required_controls))
    for layer in layers:
        counts = torch.as_tensor(
            artifact["expert_counts_per_layer"][layer], dtype=torch.int64
        )
        routed = int(artifact["routed_tokens_per_layer"][layer])
        layer_top_k = int(artifact["top_k_per_layer"][layer])
        if routed <= 0 or layer_top_k != int(top_k) or int(counts.sum()) != routed * top_k:
            raise ValueError(f"global dispatch conservation failed for layer {layer}")
        routing = artifact["routing_sufficient_statistics_per_layer"][layer]
        if any(
            int(routing[name]) != routed
            for name in (
                "score_count",
                "margin_token_count",
                "gain_token_count",
                "selected_gain_entropy_count",
            )
        ) or int(routing["override_slot_denominator"]) != routed * top_k:
            raise ValueError(f"global routing denominators differ for layer {layer}")
        if int(sum(routing["unbiased_shadow_counts"])) != routed * top_k:
            raise ValueError(f"global shadow routing does not conserve layer {layer}")
        centroid_counts = torch.as_tensor(
            artifact["centroid_sufficient_statistics_per_layer"][layer][
                "assignment_counts"
            ],
            dtype=torch.int64,
        )
        if not torch.equal(centroid_counts, counts):
            raise ValueError(f"global centroid assignments differ for layer {layer}")
        category_total = sum(
            (
                torch.as_tensor(value, dtype=torch.int64)
                for value in artifact["category_counts_per_layer"][layer].values()
            ),
            torch.zeros_like(counts),
        )
        if not torch.equal(category_total, counts):
            raise ValueError(f"global category assignments differ for layer {layer}")
        observed_controls = set(
            map(str, artifact["control_counts_per_layer"][layer])
        )
        if observed_controls != controls:
            raise ValueError(f"global required controls differ for layer {layer}")
        for control, groups in artifact["control_counts_per_layer"][layer].items():
            total = sum(
                (torch.as_tensor(value, dtype=torch.int64) for value in groups.values()),
                torch.zeros_like(counts),
            )
            if not torch.equal(total, counts):
                raise ValueError(
                    f"global control {control} does not conserve layer {layer}"
                )
        output = artifact["output_similarity_sufficient_statistics_per_layer"][layer]
        expert_count = int(counts.numel())
        if (
            int(output["sample_token_count"]) != int(expected_probe_count)
            or int(output["pes_denominator"])
            != int(expected_probe_count) * expert_count * (expert_count - 1)
            or torch.as_tensor(output["cosine_sum_matrix"]).shape
            != (expert_count, expert_count)
        ):
            raise ValueError(f"global PES contract differs for layer {layer}")
        level2 = artifact["output_similarity_metrics_per_layer"][layer]
        quantile_percents = list(level2.get("output_norm_quantile_percents", ()))
        if (
            int(level2.get("sample_token_count", -1)) != int(expected_probe_count)
            or list(level2.get("sample_identities", ())) != list(output["sample_identities"])
            or torch.as_tensor(level2.get("output_norm_quantiles_per_expert", ())).shape
            != (expert_count, len(quantile_percents))
            or torch.as_tensor(
                level2.get("raw_output_covariance_singular_values_per_expert", ())
            ).shape
            != (expert_count, int(level2.get("raw_output_covariance_rank_limit", -1)))
        ):
            raise ValueError(f"global Level-2 output contract differs for layer {layer}")
        for field in (
            "raw_output_covariance_numerical_rank_per_expert",
            "raw_output_covariance_effective_rank_per_expert",
            "raw_output_covariance_stable_rank_per_expert",
            "centered_output_mean_max_abs_per_expert",
        ):
            values = torch.as_tensor(level2.get(field, ()))
            if values.shape != (expert_count,) or not torch.isfinite(values).all():
                raise ValueError(f"global Level-2 vector differs for layer {layer}: {field}")
    probe_rank_records = []
    owned_global: list[str] = []
    for record in ranks:
        prediction = record.get("prediction_sufficient_statistics", {})
        owned = list(map(str, prediction.get("sample_identities", [])))
        owned_global.extend(owned)
        probe_rank_records.append(
            {
                "owned_identities": owned,
                "prediction": prediction,
                "pes_per_layer": record.get(
                    "output_similarity_sufficient_statistics_per_layer", {}
                ),
                "route_signature": record.get("route_signature_sample", {}),
                "reconstruction_per_layer": record.get(
                    "reconstruction_sample_per_layer", {}
                ),
                "layer_pairs": record.get(
                    "layer_pair_agreement_sufficient_statistics", {}
                ),
            }
        )
    if len(owned_global) != int(expected_probe_count):
        raise ValueError("global shared probe count differs from the suite contract")
    shared_probe = validate_shared_probe_contract(
        rank_records=probe_rank_records,
        expected_layers=layers,
        expected_identities=owned_global,
        top_k=top_k,
    )
    merged_probe = artifact.get("shared_probe_identity", {})
    if (
        int(merged_probe.get("sample_tokens", -1)) != expected_probe_count
        or list(map(str, merged_probe.get("sample_identities", [])))
        != shared_probe["sample_identities"]
    ):
        raise ValueError("merged shared probe identity differs from rank ownership")
    prediction = artifact.get("prediction_sufficient_statistics", {})
    if (
        int(prediction.get("target_count", -1)) != int(expected_probe_count)
        or int(sum(prediction.get("ece_count", ()))) != int(expected_probe_count)
        or int(
            sum(prediction.get("token_nll_histogram", {}).get("counts", ()))
            + int(prediction.get("token_nll_histogram", {}).get("overflow", 0))
        )
        != int(expected_probe_count)
        or list(map(str, prediction.get("sample_identities", [])))
        != shared_probe["sample_identities"]
    ):
        raise ValueError("global prediction contract differs from the shared probe")
    diagnostics = artifact.get("checkpoint_diagnostics", {})
    if set(map(str, diagnostics)) != expected_set:
        raise ValueError("checkpoint diagnostics missed canonical layers")
    validated = dict(artifact)
    validated["global_validation_contract"] = {
        "canonical_layers": list(layers),
        "rank_count": int(expected_rank_count),
        "shared_probe_count": int(expected_probe_count),
        "shared_probe_identities": shared_probe["sample_identities"],
        "required_controls": sorted(controls),
    }
    validated["validation_status"] = _VALIDATED_GLOBAL
    return validated


@contextmanager
def observe_typed_call(
    *, owner: Any, attribute: str, on_result: Callable[[tuple[Any, ...], dict[str, Any], Any], None]
) -> Iterator[None]:
    """Observe one explicitly named callable without changing its call contract."""
    original = getattr(owner, attribute)
    if not callable(original):
        raise ValueError(f"typed observer endpoint is not callable: {attribute}")

    @wraps(original)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        result = original(*args, **kwargs)
        on_result(args, kwargs, result)
        return result

    setattr(owner, attribute, wrapper)
    try:
        yield
    finally:
        if getattr(owner, attribute) is not wrapper:
            raise RuntimeError(f"typed observer endpoint changed before restore: {attribute}")
        setattr(owner, attribute, original)


def require_suite_visible_identity(value: str) -> str:
    lowered = value.lower()
    if "moe" not in lowered:
        raise ValueError("new visible identity must contain the workload family marker moe")
    if any(part in lowered for part in _FORBIDDEN_VISIBLE_IDENTITY_PARTS):
        raise ValueError("new visible identity contains a forbidden historical owner")
    return value


def suite_job_role(job_type: str) -> str:
    for role, visible_job_type in SUITE_WANDB_JOB_TYPES.items():
        if job_type == visible_job_type:
            return role
    raise ValueError("W&B job type must be a canonical validation-only identity")


def resolve_suite_visible_identity(
    *, method: str, job_role: str, attempt: str
) -> dict[str, str]:
    if job_role not in SUITE_WANDB_JOB_TYPES:
        raise ValueError("suite job role must be validation-smoke or validation-full")
    values = {
        "group": SUITE_VISIBLE_IDENTITY,
        "job_type": SUITE_WANDB_JOB_TYPES[job_role],
        "display_name": (
            f"{SUITE_VISIBLE_IDENTITY}--{method}--{job_role}--attempt-{attempt}"
        ),
        "manifest_basename": SUITE_MANIFEST_BASENAME,
    }
    for value in values.values():
        require_suite_visible_identity(value)
    return values


def require_layer_coverage(
    *, producer: str, observed: Mapping[str, Any], expected: set[str]
) -> None:
    observed_layers = set(observed)
    if observed_layers != expected:
        raise RuntimeError(
            f"required metric producer {producer} missed one or more layers: "
            f"missing={sorted(expected - observed_layers)} "
            f"unexpected={sorted(observed_layers - expected)}"
        )


def _as_counts(counts: torch.Tensor) -> torch.Tensor:
    result = torch.as_tensor(counts, dtype=torch.float64).flatten()
    if result.numel() == 0 or torch.any(result < 0) or not torch.isfinite(result).all():
        raise ValueError("expert counts must be finite nonnegative values")
    return result


def finalize_expert_load(counts: torch.Tensor) -> dict[str, float | int]:
    """Finalize nonlinear load statistics from already globally summed counts."""
    values = _as_counts(counts)
    assignments = int(values.sum().item())
    if assignments <= 0:
        raise ValueError("expert counts must contain at least one assignment")
    expert_count = int(values.numel())
    mean = values.mean()
    deviations = values - mean
    probabilities = values / values.sum()
    positive = probabilities[probabilities > 0]
    entropy = float(-(positive * positive.log()).sum().item())
    normalized_entropy = entropy / math.log(expert_count) if expert_count > 1 else 1.0
    sorted_values = values.sort().values
    indices = torch.arange(1, expert_count + 1, dtype=torch.float64)
    gini = float(
        ((2.0 * indices - expert_count - 1.0) * sorted_values).sum().item()
        / (expert_count * values.sum().item())
    )
    zero_count = int((values == 0).sum().item())
    load_fraction = probabilities
    uniform = 1.0 / expert_count
    relative_deviation = load_fraction / uniform - 1.0
    absolute_relative_deviation = relative_deviation.abs()
    overload = (load_fraction - uniform).clamp_min(0).sort(descending=True).values
    overload_total = float(overload.sum().item())

    def overload_concentration(size: int) -> float | None:
        if overload_total == 0.0:
            return None
        return float(overload[: min(size, expert_count)].sum().item() / overload_total)

    per_expert = []
    for expert_id in range(expert_count):
        deviation = float(relative_deviation[expert_id].item())

        def label(tolerance: float) -> str:
            if abs(deviation) <= tolerance:
                return "within_tolerance"
            return "hot" if deviation > 0 else "cold"

        per_expert.append(
            {
                "expert_id": expert_id,
                "count": int(values[expert_id].item()),
                "load_fraction": float(load_fraction[expert_id].item()),
                "relative_deviation": deviation,
                "absolute_relative_deviation": abs(deviation),
                "tolerance_10pct_label": label(0.10),
                "tolerance_20pct_label": label(0.20),
            }
        )
    return {
        "assignments": assignments,
        "mean": float(mean.item()),
        "maxvio": float((values.max() - mean).div(mean).item()),
        "mard": float((deviations.abs().mean() / mean).item()),
        "cv": float((values.std(unbiased=False) / mean).item()),
        "gini": gini,
        "entropy": entropy,
        "normalized_entropy": normalized_entropy,
        "effective_expert_count": math.exp(entropy),
        "zero_expert_count": zero_count,
        "zero_expert_fraction": zero_count / expert_count,
        "max_load_fraction": float(load_fraction.max().item()),
        "min_load_fraction": float(load_fraction.min().item()),
        "max_to_mean": float(values.max().div(mean).item()),
        "min_to_mean": float(values.min().div(mean).item()),
        "range_to_mean": float((values.max() - values.min()).div(mean).item()),
        "hottest_expert_id": int(values.argmax().item()),
        "coldest_expert_id": int(values.argmin().item()),
        "total_variation": float(0.5 * (load_fraction - uniform).abs().sum().item()),
        "fraction_within_10pct": float((absolute_relative_deviation <= 0.10).double().mean()),
        "fraction_within_20pct": float((absolute_relative_deviation <= 0.20).double().mean()),
        "absolute_relative_deviation_quantiles": {
            str(percent): float(
                torch.quantile(absolute_relative_deviation, percent / 100.0).item()
            )
            for percent in (50, 75, 90, 95, 100)
        },
        "overload_concentration": {
            f"top_{size}": overload_concentration(size) for size in (1, 2, 4)
        },
        "per_expert": per_expert,
    }


def _window_load_summary(
    *,
    global_counts: torch.Tensor,
    window_counts: Iterable[torch.Tensor],
    bad_window_mard_thresholds: Iterable[float],
) -> dict[str, Any]:
    windows = [_as_counts(counts) for counts in window_counts]
    if not windows:
        return {
            "per_window": [],
            "mard_quantiles": {},
            "cv_quantiles": {},
            "maxvio_quantiles": {},
            "hot_expert_fraction": [],
            "hot_threshold_persistence_per_expert": {},
            "top_window_excess_contribution": {},
            "cancellation_ratio": None,
        }
    metrics = [finalize_expert_load(counts) for counts in windows]
    thresholds = tuple(float(value) for value in bad_window_mard_thresholds)
    if not thresholds or any(value <= 0 for value in thresholds):
        raise ValueError("bad-window MARD thresholds must be positive")

    def quantiles(field: str) -> dict[str, float]:
        values = torch.tensor([float(item[field]) for item in metrics], dtype=torch.float64)
        return {
            str(percent): float(torch.quantile(values, percent / 100.0).item())
            for percent in (50, 75, 90, 95, 99)
        }

    hottest = torch.tensor([int(item["hottest_expert_id"]) for item in metrics])
    expert_count = int(windows[0].numel())
    hot_fraction = torch.bincount(hottest, minlength=expert_count).double() / len(windows)
    excess = torch.tensor(
        [float(item["total_variation"]) * float(counts.sum()) for item, counts in zip(metrics, windows, strict=True)],
        dtype=torch.float64,
    )
    excess_total = float(excess.sum().item())
    sorted_excess = excess.sort(descending=True).values
    top_contribution: dict[str, float | None] = {}
    for percent in (1, 5, 10):
        take = max(1, math.ceil(len(windows) * percent / 100.0))
        top_contribution[str(percent)] = (
            float(sorted_excess[:take].sum().item() / excess_total)
            if excess_total > 0
            else None
        )
    weights = torch.tensor([float(counts.sum()) for counts in windows], dtype=torch.float64)
    weights /= weights.sum()
    local_mard = torch.tensor([float(item["mard"]) for item in metrics], dtype=torch.float64)
    denominator = float((weights * local_mard).sum().item())
    global_mard = float(finalize_expert_load(global_counts)["mard"])
    return {
        "per_window": metrics,
        "mard_quantiles": quantiles("mard"),
        "cv_quantiles": quantiles("cv"),
        "maxvio_quantiles": quantiles("maxvio"),
        "hot_expert_fraction": hot_fraction.tolist(),
        "hot_threshold_persistence_per_expert": {
            str(threshold): [
                sum(
                    float(window["per_expert"][expert]["relative_deviation"]) > threshold
                    for window in metrics
                )
                / len(metrics)
                for expert in range(expert_count)
            ]
            for threshold in thresholds
        },
        "top_window_excess_contribution": top_contribution,
        "cancellation_ratio": global_mard / denominator if denominator > 0 else None,
        "bad_window_fraction_by_mard_threshold": {
            str(threshold): sum(float(item["mard"]) > threshold for item in metrics)
            / len(metrics)
            for threshold in thresholds
        },
    }


def _entropy(probabilities: torch.Tensor) -> float:
    positive = probabilities[probabilities > 0]
    return float(-(positive * positive.log()).sum().item())


def _quantiles_from_fixed_histogram(
    *, counts: torch.Tensor, minimum: float, maximum: float, underflow: int, overflow: int
) -> dict[str, float | None]:
    counts = torch.as_tensor(counts, dtype=torch.int64)
    in_range = int(counts.sum().item())
    total = int(underflow) + in_range + int(overflow)
    if total <= 0:
        raise ValueError("histogram contains no observations")
    cumulative = counts.cumsum(0)
    width = (maximum - minimum) / len(counts)
    result: dict[str, float | None] = {}
    for percent in (1, 5, 25, 50, 75, 95, 99):
        target = max(1, math.ceil(total * percent / 100.0))
        if target <= underflow or target > underflow + in_range:
            result[str(percent)] = None
        else:
            index = int(
                torch.searchsorted(cumulative, torch.tensor(target - underflow)).item()
            )
            result[str(percent)] = minimum + (index + 0.5) * width
    return result


def histogram_quantiles_with_overflow(
    *,
    counts: torch.Tensor,
    edges: list[float],
    overflow: int,
    percents: Iterable[int] = (1, 5, 25, 50, 75, 95, 99),
) -> dict[str, dict[str, float | str | None]]:
    histogram = torch.as_tensor(counts, dtype=torch.int64)
    if histogram.ndim != 1 or len(edges) != histogram.numel() + 1:
        raise ValueError("histogram counts and edges are incompatible")
    if (histogram < 0).any() or overflow < 0:
        raise ValueError("histogram counts and overflow must be nonnegative")
    in_range = int(histogram.sum().item())
    total = in_range + int(overflow)
    cumulative = histogram.cumsum(0)
    result: dict[str, dict[str, float | str | None]] = {}
    for percent in percents:
        target = max(1, math.ceil(total * int(percent) / 100.0)) if total else 0
        if target == 0:
            result[str(percent)] = {"value": None, "status": "EMPTY_POPULATION"}
        elif target > in_range:
            result[str(percent)] = {
                "value": None,
                "status": "ABOVE_HISTOGRAM_MAX",
                "lower_bound": float(edges[-1]),
            }
        else:
            index = int(torch.searchsorted(cumulative, torch.tensor(target)).item())
            result[str(percent)] = {
                "value": (float(edges[index]) + float(edges[index + 1])) / 2.0,
                "status": "IN_RANGE_BIN_MIDPOINT",
            }
    return result


def finalize_category_routing(
    category_counts: Mapping[str, Iterable[int]],
) -> dict[str, Any]:
    """Finalize C-I10 observational category metrics from global joint counts."""
    categories = sorted(category_counts)
    if not categories:
        raise ValueError("category routing requires at least one category")
    joint = torch.stack(
        [torch.as_tensor(category_counts[key], dtype=torch.float64) for key in categories]
    )
    if joint.ndim != 2 or joint.shape[1] == 0 or torch.any(joint < 0):
        raise ValueError("category routing counts must be finite nonnegative vectors")
    total = float(joint.sum().item())
    if total <= 0 or not torch.isfinite(joint).all():
        raise ValueError("category routing counts must contain assignments")
    category_totals = joint.sum(dim=1)
    expert_totals = joint.sum(dim=0)
    category_probabilities = category_totals / total
    expert_probabilities = expert_totals / total
    joint_probabilities = joint / total

    conditioned: dict[str, Any] = {}
    conditional_distributions: dict[str, torch.Tensor] = {}
    for category_index, category in enumerate(categories):
        distribution = joint[category_index] / category_totals[category_index]
        conditional_distributions[category] = distribution
        sorted_mass = distribution.sort(descending=True).values
        conditioned[category] = {
            "assignment_count": int(category_totals[category_index].item()),
            "expert_distribution": distribution.tolist(),
            "entropy": _entropy(distribution),
            "effective_expert_count": math.exp(_entropy(distribution)),
            "top_mass": {
                f"top_{size}": float(sorted_mass[: min(size, len(sorted_mass))].sum().item())
                for size in (1, 2, 4)
            },
        }

    pairwise: dict[str, dict[str, float]] = {key: {} for key in categories}
    for left in categories:
        for right in categories:
            left_distribution = conditional_distributions[left]
            right_distribution = conditional_distributions[right]
            midpoint = 0.5 * (left_distribution + right_distribution)

            def kl(source: torch.Tensor) -> torch.Tensor:
                positive = source > 0
                return (source[positive] * (source[positive] / midpoint[positive]).log()).sum()

            pairwise[left][right] = float(0.5 * (kl(left_distribution) + kl(right_distribution)))

    expected = category_probabilities[:, None] * expert_probabilities[None, :]
    positive = joint_probabilities > 0
    mutual_information = float(
        (
            joint_probabilities[positive]
            * (joint_probabilities[positive] / expected[positive]).log()
        ).sum().item()
    )
    category_entropy = _entropy(category_probabilities)
    expert_entropy = _entropy(expert_probabilities)
    normalization = math.sqrt(category_entropy * expert_entropy)

    per_expert = []
    for expert_id in range(joint.shape[1]):
        count = expert_totals[expert_id]
        if count == 0:
            purity = None
            coverage = 0
            effective_count = None
        else:
            distribution = joint[:, expert_id] / count
            purity = float(distribution.max().item())
            coverage = int((distribution > 0).sum().item())
            effective_count = math.exp(_entropy(distribution))
        per_expert.append(
            {
                "expert_id": expert_id,
                "category_purity": purity,
                "category_coverage_nonzero": coverage,
                "effective_category_count": effective_count,
            }
        )

    return {
        "conditioned_on_category": conditioned,
        "pairwise_jensen_shannon": pairwise,
        "mutual_information": mutual_information,
        "normalized_mutual_information": (
            mutual_information / normalization if normalization > 0 else None
        ),
        "per_expert": per_expert,
    }


def _sum_counts(groups: Iterable[torch.Tensor], expert_count: int) -> torch.Tensor:
    total = torch.zeros(expert_count, dtype=torch.int64)
    for counts in groups:
        item = torch.as_tensor(counts, dtype=torch.int64).flatten()
        if item.shape != total.shape or torch.any(item < 0):
            raise ValueError("assignment conservation failed: malformed group counts")
        total += item
    return total


def assert_assignment_conservation(
    *,
    global_counts: torch.Tensor,
    routed_tokens: int,
    top_k: int,
    category_counts: Mapping[str, torch.Tensor],
    document_counts: Mapping[str, torch.Tensor],
    window_counts: Iterable[torch.Tensor],
    category_token_counts: Mapping[str, int],
    document_token_counts: Mapping[str, int],
    window_token_counts: Iterable[int],
) -> None:
    global_counts = torch.as_tensor(global_counts, dtype=torch.int64).flatten()
    expected = int(routed_tokens) * int(top_k)
    if expected <= 0 or int(global_counts.sum()) != expected:
        raise ValueError("assignment conservation failed for global counts")

    def validate_named(
        name: str,
        groups: Mapping[str, torch.Tensor],
        tokens: Mapping[str, int],
    ) -> None:
        if set(groups) != set(tokens):
            raise ValueError(f"assignment conservation failed for {name} identities")
        for key, counts in groups.items():
            if int(torch.as_tensor(counts).sum()) != int(tokens[key]) * int(top_k):
                raise ValueError(f"assignment conservation failed for {name} {key}")
        if not torch.equal(_sum_counts(groups.values(), len(global_counts)), global_counts):
            raise ValueError(f"assignment conservation failed for {name} totals")

    validate_named("category", category_counts, category_token_counts)
    validate_named("document", document_counts, document_token_counts)
    windows = list(window_counts)
    window_tokens = list(window_token_counts)
    if len(windows) != len(window_tokens):
        raise ValueError("assignment conservation failed for window identities")
    for index, (counts, tokens) in enumerate(zip(windows, window_tokens, strict=True)):
        if int(torch.as_tensor(counts).sum()) != int(tokens) * int(top_k):
            raise ValueError(f"assignment conservation failed for window {index}")
    if not torch.equal(_sum_counts(windows, len(global_counts)), global_counts):
        raise ValueError("assignment conservation failed for window totals")


def route_disagreement(
    *, actual: torch.Tensor, shadow: torch.Tensor, num_experts: int
) -> dict[str, Any]:
    actual = torch.as_tensor(actual, dtype=torch.long)
    shadow = torch.as_tensor(shadow, dtype=torch.long)
    if actual.shape != shadow.shape or actual.ndim != 2:
        raise ValueError("actual and shadow routes must have identical [token, slot] shape")
    changed = actual.ne(shadow)
    return {
        "actual_counts": torch.bincount(actual.flatten(), minlength=num_experts),
        "shadow_counts": torch.bincount(shadow.flatten(), minlength=num_experts),
        "changed_slots": int(changed.sum()),
        "slot_denominator": int(changed.numel()),
        "override_rate": float(changed.float().mean()),
        "changed_tokens": int(changed.any(dim=1).sum()),
        "changed_token_rate": float(changed.any(dim=1).float().mean()),
    }


def _distribution(values: torch.Tensor, quantiles: Iterable[int]) -> dict[str, Any]:
    values = torch.as_tensor(values, dtype=torch.float64).flatten()
    if values.numel() == 0 or not torch.isfinite(values).all():
        raise ValueError("distribution requires finite observations")
    return {
        "count": int(values.numel()),
        "mean": float(values.mean().item()),
        "std": float(values.std(unbiased=False).item()),
        "quantiles": {
            str(percent): float(torch.quantile(values, percent / 100.0).item())
            for percent in quantiles
        },
    }


def finalize_routing_batch(
    *,
    base_scores: torch.Tensor,
    selection_scores: torch.Tensor,
    actual_indices: torch.Tensor,
    gains: torch.Tensor,
    score_convention: str,
) -> dict[str, Any]:
    """Summarize one authoritative routing population without recomputing dispatch."""
    base = torch.as_tensor(base_scores, dtype=torch.float64)
    selection = torch.as_tensor(selection_scores, dtype=torch.float64)
    actual = torch.as_tensor(actual_indices, dtype=torch.int64)
    selected_gains = torch.as_tensor(gains, dtype=torch.float64)
    if (
        base.ndim != 2
        or selection.shape != base.shape
        or actual.ndim != 2
        or selected_gains.shape != actual.shape
        or actual.shape[0] != base.shape[0]
        or not score_convention
    ):
        raise ValueError("routing batch tensors or score convention are malformed")
    token_count, expert_count = base.shape
    top_k = actual.shape[1]
    if token_count == 0 or top_k <= 0 or top_k >= expert_count:
        raise ValueError("routing batch requires tokens and Top-K below expert count")
    if not torch.isfinite(base).all() or not torch.isfinite(selection).all():
        raise ValueError("routing scores must be finite")
    if torch.any(actual < 0) or torch.any(actual >= expert_count):
        raise ValueError("actual route contains an invalid expert")
    sorted_selection = selection.sort(dim=1, descending=True).values
    margins = sorted_selection[:, top_k - 1] - sorted_selection[:, top_k]
    shadow = base.topk(top_k, dim=1).indices
    actual_membership = torch.zeros_like(base, dtype=torch.bool)
    shadow_membership = torch.zeros_like(base, dtype=torch.bool)
    actual_membership.scatter_(1, actual, True)
    shadow_membership.scatter_(1, shadow, True)
    changed_per_token = (actual_membership & ~shadow_membership).sum(dim=1)
    gain_sums = selected_gains.sum(dim=1)
    normalized_gains = selected_gains / gain_sums[:, None].clamp_min(torch.finfo(torch.float64).tiny)
    positive = normalized_gains > 0
    selected_gain_entropy = torch.where(
        positive,
        -(normalized_gains * normalized_gains.clamp_min(torch.finfo(torch.float64).tiny).log()),
        torch.zeros_like(normalized_gains),
    ).sum(dim=1)
    margin_distribution = _distribution(margins, (1, 5, 25, 50, 75, 95, 99))
    margin_distribution["token_count"] = margin_distribution.pop("count")
    return {
        "score_convention": score_convention,
        "score_sum_per_expert": base.sum(dim=0).tolist(),
        "score_sq_sum_per_expert": base.square().sum(dim=0).tolist(),
        "score_count": token_count,
        "score_mean_per_expert": base.mean(dim=0).tolist(),
        "score_std_per_expert": base.std(dim=0, unbiased=False).tolist(),
        "score_quantiles": {
            str(percent): float(torch.quantile(base.flatten(), percent / 100.0).item())
            for percent in (1, 5, 25, 50, 75, 95, 99)
        },
        "margin": margin_distribution,
        "gain_sum": _distribution(gain_sums, (1, 5, 25, 50, 75, 95, 99)),
        "selected_gain_entropy": _distribution(
            selected_gain_entropy, (1, 5, 25, 50, 75, 95, 99)
        ),
        "gain_sum_per_expert": torch.zeros(expert_count, dtype=torch.float64)
        .scatter_add_(0, actual.flatten(), selected_gains.flatten())
        .tolist(),
        "unbiased_shadow_counts": torch.bincount(
            shadow.flatten(), minlength=expert_count
        ).tolist(),
        "override": {
            "changed_slots": int(changed_per_token.sum().item()),
            "slot_denominator": token_count * top_k,
            "rate": float(changed_per_token.sum().item() / (token_count * top_k)),
            "changed_tokens": int((changed_per_token > 0).sum().item()),
            "token_denominator": token_count,
        },
    }


def finalize_router_matrix(weight: torch.Tensor) -> dict[str, Any]:
    matrix = torch.as_tensor(weight, dtype=torch.float64)
    if matrix.ndim != 2 or min(matrix.shape) == 0 or not torch.isfinite(matrix).all():
        raise ValueError("router matrix must be a finite nonempty matrix")
    singular = torch.linalg.svdvals(matrix)
    largest = singular[0]
    tolerance = max(matrix.shape) * torch.finfo(matrix.dtype).eps * largest
    numerical_rank = int((singular > tolerance).sum().item())
    mass = singular / singular.sum().clamp_min(torch.finfo(matrix.dtype).tiny)
    effective_rank = math.exp(_entropy(mass))
    smallest = singular[-1]
    pairwise = torch.nn.functional.normalize(matrix, dim=1) @ torch.nn.functional.normalize(
        matrix, dim=1
    ).T
    return {
        "dtype": str(matrix.dtype),
        "backend": matrix.device.type,
        "row_norms": torch.linalg.vector_norm(matrix, dim=1).tolist(),
        "pairwise_cosine_matrix": pairwise.tolist(),
        "singular_values": singular.tolist(),
        "spectral_norm": float(largest.item()),
        "condition_number": float((largest / smallest).item()) if smallest > 0 else None,
        "condition_number_status": (
            "FINITE" if smallest > 0 else "POSITIVE_INFINITY_ZERO_SINGULAR_VALUE"
        ),
        "numerical_rank": numerical_rank,
        "effective_rank": effective_rank,
        "stable_rank": float((matrix.square().sum() / largest.square()).item()),
        "top_two_singular_gap": (
            float(((singular[0] - singular[1]) / singular[0]).item())
            if singular.numel() > 1 and singular[0] > 0
            else None
        ),
    }


def _materialize_read_only(tensor: torch.Tensor) -> torch.Tensor:
    value = tensor.detach()
    full_tensor = getattr(value, "full_tensor", None)
    if callable(full_tensor):
        value = full_tensor()
    return value.to("cpu", torch.float64)


def _bias_distribution(bias: torch.Tensor) -> dict[str, Any]:
    values = _materialize_read_only(bias).flatten()
    if values.numel() == 0 or not torch.isfinite(values).all():
        raise ValueError("bias state must be a finite nonempty vector")
    return {
        "values": values.tolist(),
        "mean": float(values.mean().item()),
        "std": float(values.std(unbiased=False).item()),
        "median": float(values.median().item()),
        "min": float(values.min().item()),
        "max": float(values.max().item()),
        "absolute_max": float(values.abs().max().item()),
        "range": float((values.max() - values.min()).item()),
        "l1_norm": float(values.abs().sum().item()),
        "l2_norm": float(torch.linalg.vector_norm(values).item()),
    }


def compute_bias_spread_ratio(
    *, bias: torch.Tensor, token_score_std_sum: float, token_count: int, eps: float = 1e-12
) -> float:
    if token_count <= 0 or token_score_std_sum < 0 or eps <= 0:
        raise ValueError("BSR requires a positive token denominator and nonnegative score spread")
    values = _materialize_read_only(bias).flatten()
    denominator = float(token_score_std_sum) / int(token_count)
    return float(values.std(unbiased=False).item() / (denominator + eps))


def collect_checkpoint_diagnostics(model_parts: Iterable[Any]) -> dict[str, Any]:
    """Collect mutually named learned-router and geometric checkpoint state."""
    result: dict[str, Any] = {}
    for part in model_parts:
        for module in part.modules():
            layer = getattr(module, "layer_idx", None)
            if not isinstance(layer, int) or bool(getattr(module, "is_dense_layer", False)):
                continue
            key = str(layer)
            if key in result:
                continue
            geometric = bool(getattr(module, "use_geometric_router", False))
            record: dict[str, Any] = {}
            if geometric:
                geo_router = getattr(module, "geo_router", None)
                centroids = _materialize_read_only(geo_router.centroids)
                normalized = torch.nn.functional.normalize(centroids, dim=1)
                record["functional_router"] = {
                    "status": "not_applicable",
                    "reason": "forward selection uses geometric centroid state",
                }
                record["geometric_direction"] = {
                    "source": "checkpoint_centroids",
                    "row_norms": torch.linalg.vector_norm(centroids, dim=1).tolist(),
                    "pairwise_cosine_matrix": (normalized @ normalized.T).tolist(),
                    "matrix_diagnostics": finalize_router_matrix(centroids),
                }
                bias = getattr(geo_router, "bias", None)
            else:
                router = getattr(getattr(module, "moe", None), "router", None)
                weight = getattr(router, "weight", None)
                if weight is None:
                    raise ValueError(f"MoE layer {layer} has no learned router matrix")
                record["functional_router"] = finalize_router_matrix(
                    _materialize_read_only(weight)
                )
                record["functional_router"]["rows"] = _materialize_read_only(
                    weight
                ).to(torch.float64).tolist()
                record["geometric_direction"] = {
                    "status": "not_applicable",
                    "reason": "forward selection uses learned functional router weights",
                }
                if hasattr(module, "hybrid_v3_centroids"):
                    centroids = _materialize_read_only(module.hybrid_v3_centroids)
                    record["side_state_centroids"] = {
                        "status": "applicable_side_state_not_forward_router",
                        "matrix_diagnostics": finalize_router_matrix(centroids),
                    }
                bias = getattr(module, "expert_bias", None)
            record["bias_distribution"] = (
                _bias_distribution(bias)
                if isinstance(bias, torch.Tensor)
                else {"status": "not_applicable", "reason": "method has no selection bias"}
            )
            result[key] = record
    if not result:
        raise ValueError("checkpoint diagnostics found no MoE layers")
    return dict(sorted(result.items(), key=lambda item: int(item[0])))


def finalize_functional_alignment(
    *,
    router_rows: torch.Tensor,
    unit_hidden_sum_per_expert: torch.Tensor,
    assignment_counts: torch.Tensor,
) -> dict[str, Any]:
    rows = torch.as_tensor(router_rows, dtype=torch.float64)
    hidden_sums = torch.as_tensor(unit_hidden_sum_per_expert, dtype=torch.float64)
    counts = torch.as_tensor(assignment_counts, dtype=torch.int64)
    if rows.ndim != 2 or hidden_sums.shape != rows.shape or counts.shape != rows.shape[:1]:
        raise ValueError("router rows, centroid sums, and counts have incompatible shapes")
    if not torch.isfinite(rows).all() or not torch.isfinite(hidden_sums).all() or (counts < 0).any():
        raise ValueError("functional alignment inputs must be finite and nonnegative")
    active = counts > 0
    if not active.any():
        raise ValueError("functional alignment requires one populated expert")
    row_directions = torch.nn.functional.normalize(rows, dim=1)
    centroid_directions = torch.nn.functional.normalize(hidden_sums, dim=1)
    cosine = (row_directions * centroid_directions).sum(dim=1)
    active_cosine = cosine[active]
    return {
        "per_expert": [
            float(cosine[index].item()) if bool(active[index]) else None
            for index in range(rows.shape[0])
        ],
        "mean": float(active_cosine.mean().item()),
        "minimum": float(active_cosine.min().item()),
        "active_expert_count": int(active.sum().item()),
        "assignment_counts": counts.tolist(),
        "centroid_construction": "global_sum_of_unit_actual_router_inputs_by_actual_assignment",
    }


def finalize_reconstruction_override(
    *,
    router_inputs: torch.Tensor,
    actual_indices: torch.Tensor,
    num_experts: int,
    qb_iters: int = 5,
) -> dict[str, Any]:
    """Compare actual Top-K with a reconstructed-centroid shadow route."""
    hidden = torch.as_tensor(router_inputs, dtype=torch.float32)
    actual = torch.as_tensor(actual_indices, dtype=torch.int64, device=hidden.device)
    if hidden.ndim != 2 or actual.ndim != 2 or hidden.shape[0] != actual.shape[0]:
        raise ValueError("reconstruction inputs and actual routes must align by token")
    if hidden.shape[0] == 0 or num_experts <= 1 or qb_iters <= 0:
        raise ValueError("reconstruction requires tokens, experts, and positive QB iterations")
    if (actual < 0).any() or (actual >= num_experts).any():
        raise ValueError("actual reconstruction assignment is out of range")
    top_k = actual.shape[1]
    directions = torch.nn.functional.normalize(hidden, dim=1)
    membership = torch.zeros(
        (hidden.shape[0], num_experts), device=hidden.device, dtype=torch.float32
    )
    membership.scatter_(1, actual, 1.0)
    counts = membership.sum(dim=0)
    centroid_sums = membership.T @ directions
    centroids = torch.zeros_like(centroid_sums)
    active = counts > 0
    centroids[active] = torch.nn.functional.normalize(centroid_sums[active], dim=1)
    affinity = directions @ centroids.T
    from custom_components.moe_load_balance_formal_v1 import quantile_bias_update

    shadow_bias = quantile_bias_update(
        scores=affinity,
        expert_bias=torch.zeros(num_experts, device=hidden.device, dtype=torch.float32),
        top_k=top_k,
        num_iters=qb_iters,
    )
    shadow = (affinity + shadow_bias.unsqueeze(0)).topk(top_k, dim=1).indices
    shadow_membership = torch.zeros_like(membership, dtype=torch.bool)
    actual_membership = membership.bool()
    shadow_membership.scatter_(1, shadow, True)
    changed = int((actual_membership & ~shadow_membership).sum().item())
    denominator = int(hidden.shape[0] * top_k)
    return {
        "override_rate": changed / denominator,
        "changed_slots": changed,
        "slot_denominator": denominator,
        "token_count": int(hidden.shape[0]),
        "top_k": int(top_k),
        "active_experts": int(active.sum().item()),
        "empty_expert_policy": "zero_centroid_before_cold_qb",
        "centroid_construction": "unit_router_input_mean_by_actual_observed_assignment",
        "dual_initialization": "zeros_cold_start",
        "qb_iterations": int(qb_iters),
        "score_convention": "cosine_to_reconstructed_centroid_plus_qb_bias",
        "dispatch_effect": "shadow_only_no_forward_intervention",
    }


def finalize_centroid_geometry(
    hidden: torch.Tensor, assignments: torch.Tensor, num_experts: int
) -> dict[str, Any]:
    directions = torch.nn.functional.normalize(
        torch.as_tensor(hidden, dtype=torch.float64), dim=1
    )
    labels = torch.as_tensor(assignments, dtype=torch.int64).flatten()
    if directions.ndim != 2 or labels.shape != (directions.shape[0],):
        raise ValueError("centroid inputs must be [token, hidden] and [token]")
    if torch.any(labels < 0) or torch.any(labels >= num_experts):
        raise ValueError("centroid assignment is out of range")
    sums = torch.zeros((num_experts, directions.shape[1]), dtype=torch.float64)
    sums.index_add_(0, labels, directions)
    counts = torch.bincount(labels, minlength=num_experts)
    active = counts > 0
    centroids = torch.zeros_like(sums)
    centroids[active] = torch.nn.functional.normalize(sums[active], dim=1)
    token_cosine = (directions * centroids.index_select(0, labels)).sum(dim=1)
    per_expert = []
    for expert in range(num_experts):
        values = token_cosine[labels == expert]
        per_expert.append(float(values.mean().item()) if values.numel() else None)
    active_values = torch.tensor(
        [value for value in per_expert if value is not None], dtype=torch.float64
    )
    active_centroids = centroids[active]
    cosine_matrix = active_centroids @ active_centroids.T
    if active_centroids.shape[0] > 1:
        pair_mask = torch.triu(torch.ones_like(cosine_matrix, dtype=torch.bool), diagonal=1)
        between = 1.0 - cosine_matrix[pair_mask]
        between_mean = float(between.mean().item())
        nearest_similarity = float(cosine_matrix.masked_fill(torch.eye(
            len(cosine_matrix), dtype=torch.bool
        ), -1.0).max(dim=1).values.max().item())
    else:
        between = torch.empty(0, dtype=torch.float64)
        between_mean = None
        nearest_similarity = None
    within = 1.0 - token_cosine
    within_mean = float(within.mean().item())
    return {
        "counts": counts.tolist(),
        "centroids": centroids.tolist(),
        "compactness": {
            "per_expert": per_expert,
            "token_weighted_mean": float(token_cosine.mean().item()),
            "active_expert_equal_mean": float(active_values.mean().item()),
            "minimum": float(active_values.min().item()),
        },
        "separation": {
            "pairwise_cosine_matrix": cosine_matrix.tolist(),
            "between_distance_mean": between_mean,
            "between_distance_min": float(between.min().item()) if between.numel() else None,
            "between_distance_max": float(between.max().item()) if between.numel() else None,
            "within_distance_token_weighted_mean": within_mean,
            "within_to_between_ratio": (
                within_mean / between_mean if between_mean is not None and between_mean > 0 else None
            ),
            "nearest_centroid_similarity": nearest_similarity,
        },
    }


def finalize_output_similarity(outputs: torch.Tensor) -> dict[str, Any]:
    values = torch.as_tensor(outputs, dtype=torch.float64)
    if values.ndim != 3 or min(values.shape) == 0 or not torch.isfinite(values).all():
        raise ValueError("expert outputs must be finite [token, expert, hidden]")
    normalized = torch.nn.functional.normalize(values, dim=2)
    matrix = torch.einsum("ned,nfd->ef", normalized, normalized) / values.shape[0]
    expert_count = values.shape[1]
    pair_mask = torch.triu(torch.ones_like(matrix, dtype=torch.bool), diagonal=1)
    pair_sum = matrix[pair_mask].sum()
    denominator = values.shape[0] * expert_count * (expert_count - 1) // 2
    numerator = pair_sum * values.shape[0]
    return {
        "sample_token_count": int(values.shape[0]),
        "cosine_matrix": matrix.tolist(),
        "pes_numerator": float(numerator.item()),
        "pes_denominator": int(denominator),
        "pes_mean": float(numerator.item() / denominator),
        "output_norm_mean_per_expert": torch.linalg.vector_norm(values, dim=2)
        .mean(dim=0)
        .tolist(),
    }


class PredictionMetricAccumulator:
    """Mergeable bounded-memory prediction statistics from detached final hidden states."""

    def __init__(
        self,
        *,
        nll_max: float = 64.0,
        nll_bins: int = 4096,
        ece_bins: int = 20,
        max_targets: int | None = None,
    ) -> None:
        if nll_max <= 0 or nll_bins <= 0 or ece_bins <= 0:
            raise ValueError("prediction histogram parameters must be positive")
        if max_targets is not None and max_targets <= 0:
            raise ValueError("prediction sample target cap must be positive")
        self.max_targets = None if max_targets is None else int(max_targets)
        self.nll_edges = torch.linspace(0.0, float(nll_max), nll_bins + 1, dtype=torch.float64)
        self.ece_edges = torch.linspace(0.0, 1.0, ece_bins + 1, dtype=torch.float64)
        self.token_nll_hist = torch.zeros(nll_bins, dtype=torch.int64)
        self.sequence_nll_hist = torch.zeros(nll_bins, dtype=torch.int64)
        self.token_nll_overflow = 0
        self.sequence_nll_overflow = 0
        self.target_count = 0
        self.sequence_count = 0
        self.sequence_nll_sum = 0.0
        self.sequence_nll_sq_sum = 0.0
        self.top_correct = {1: 0, 5: 0, 10: 0}
        self.entropy_sum = 0.0
        self.true_probability_sum = 0.0
        self.ece_count = torch.zeros(ece_bins, dtype=torch.int64)
        self.ece_confidence_sum = torch.zeros(ece_bins, dtype=torch.float64)
        self.ece_correct_count = torch.zeros(ece_bins, dtype=torch.int64)
        self.sample_identities: list[str] = []

    def _append_sample_identities(self, identities: Iterable[str]) -> None:
        values = list(map(str, identities))
        combined = self.sample_identities + values
        if len(combined) != len(set(combined)):
            raise ValueError("prediction sample identity repeated across validation batches")
        self.sample_identities = combined

    def _nll_histogram_add(self, owner: torch.Tensor, values: torch.Tensor) -> int:
        cpu = values.detach().to("cpu", torch.float64)
        overflow = int((cpu >= self.nll_edges[-1]).sum().item())
        in_range = cpu[cpu < self.nll_edges[-1]]
        if in_range.numel():
            owner += torch.histogram(in_range, bins=self.nll_edges).hist.to(torch.int64)
        return overflow

    @torch.no_grad()
    def update(
        self,
        *,
        hidden: torch.Tensor,
        labels: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        chunk_tokens: int = 64,
        sample_identities: Iterable[str] | None = None,
        required_sample_identities: Iterable[str] | None = None,
        required_sample_rows: torch.Tensor | Iterable[int] | None = None,
    ) -> None:
        states = torch.as_tensor(hidden).detach()
        targets = torch.as_tensor(labels, device=states.device, dtype=torch.long).detach()
        if states.ndim != 3 or targets.shape != states.shape[:2] or chunk_tokens <= 0:
            raise ValueError("prediction inputs must be [batch, sequence, hidden] and [batch, sequence]")
        shifted = torch.cat((targets[:, 1:], torch.full_like(targets[:, :1], -100)), dim=1)
        selection_mask: torch.Tensor | None = None
        if required_sample_rows is not None:
            if sample_identities is not None or required_sample_identities is None:
                raise ValueError("direct prediction sample rows require only their identities")
            required = [str(value) for value in required_sample_identities]
            rows = torch.as_tensor(required_sample_rows, dtype=torch.long).flatten()
            if (
                rows.numel() != len(required)
                or rows.numel() != torch.unique(rows).numel()
                or len(required) != len(set(required))
                or bool((rows < 0).any().item())
                or bool((rows >= states.shape[0] * states.shape[1]).any().item())
                or (self.max_targets is not None and len(required) > self.max_targets)
            ):
                raise ValueError("prediction required sample rows are invalid")
            selection_mask = torch.zeros(
                states.shape[:2], device=states.device, dtype=torch.bool
            )
            selection_mask.flatten()[rows.to(states.device)] = True
            self._append_sample_identities(required)
        elif required_sample_identities is not None:
            if sample_identities is None:
                raise ValueError("required prediction identities need aligned sample identities")
            identities = [str(value) for value in sample_identities]
            required = [str(value) for value in required_sample_identities]
            if len(identities) != states.shape[0] * states.shape[1]:
                raise ValueError("prediction sample identities do not align with hidden tokens")
            if len(required) != len(set(required)) or (
                self.max_targets is not None and len(required) > self.max_targets
            ):
                raise ValueError("prediction required sample identities are invalid")
            position_by_identity = {identity: index for index, identity in enumerate(identities)}
            if any(identity not in position_by_identity for identity in required):
                raise ValueError("prediction required identity is absent from this batch")
            selection_mask = torch.zeros(
                states.shape[:2], device=states.device, dtype=torch.bool
            )
            flat_mask = selection_mask.flatten()
            flat_mask[
                torch.tensor(
                    [position_by_identity[identity] for identity in required],
                    device=states.device,
                    dtype=torch.long,
                )
            ] = True
            self._append_sample_identities(required)
        for sequence_index in range(states.shape[0]):
            if self.max_targets is not None and self.target_count >= self.max_targets:
                break
            sequence_nll_sum = 0.0
            sequence_targets = 0
            for start in range(0, states.shape[1], chunk_tokens):
                if self.max_targets is not None and self.target_count >= self.max_targets:
                    break
                end = min(start + chunk_tokens, states.shape[1])
                chunk_targets = shifted[sequence_index, start:end]
                valid = chunk_targets != -100
                if selection_mask is not None:
                    valid &= selection_mask[sequence_index, start:end]
                if not bool(valid.any().item()):
                    continue
                chunk_hidden = states[sequence_index, start:end][valid]
                chunk_targets = chunk_targets[valid]
                if self.max_targets is not None:
                    remaining = self.max_targets - self.target_count
                    chunk_hidden = chunk_hidden[:remaining]
                    chunk_targets = chunk_targets[:remaining]
                logits = torch.nn.functional.linear(chunk_hidden, weight, bias).float()
                log_probabilities = torch.log_softmax(logits, dim=-1)
                probabilities = log_probabilities.exp()
                nll = -log_probabilities.gather(1, chunk_targets[:, None]).squeeze(1)
                count = int(nll.numel())
                self.target_count += count
                sequence_targets += count
                nll_sum = float(nll.sum(dtype=torch.float64).item())
                sequence_nll_sum += nll_sum
                self.token_nll_overflow += self._nll_histogram_add(self.token_nll_hist, nll)
                for top_k in self.top_correct:
                    selected = logits.topk(min(top_k, logits.shape[1]), dim=1).indices
                    self.top_correct[top_k] += int(
                        selected.eq(chunk_targets[:, None]).any(dim=1).sum().item()
                    )
                entropy = -(probabilities * log_probabilities).sum(dim=1)
                self.entropy_sum += float(entropy.sum(dtype=torch.float64).item())
                self.true_probability_sum += float((-nll).exp().sum(dtype=torch.float64).item())
                confidence, prediction = probabilities.max(dim=1)
                correct = prediction.eq(chunk_targets)
                bins = torch.bucketize(confidence, self.ece_edges.to(confidence.device)[1:-1])
                self.ece_count += torch.bincount(
                    bins.cpu(), minlength=len(self.ece_count)
                ).to(torch.int64)
                self.ece_confidence_sum.scatter_add_(
                    0, bins.cpu(), confidence.to("cpu", torch.float64)
                )
                self.ece_correct_count.scatter_add_(
                    0, bins.cpu(), correct.to("cpu", torch.int64)
                )
            if sequence_targets:
                sequence_value = sequence_nll_sum / sequence_targets
                sequence_mean = torch.tensor([sequence_value])
                self.sequence_nll_overflow += self._nll_histogram_add(
                    self.sequence_nll_hist, sequence_mean
                )
                self.sequence_count += 1
                self.sequence_nll_sum += sequence_value
                self.sequence_nll_sq_sum += sequence_value * sequence_value

    def finalize(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "sample_target_cap": self.max_targets,
            "sample_identities": list(getattr(self, "sample_identities", [])),
            "target_count": self.target_count,
            "sequence_count": self.sequence_count,
            "sequence_nll_sum": self.sequence_nll_sum,
            "sequence_nll_sq_sum": self.sequence_nll_sq_sum,
            "top1_correct": self.top_correct[1],
            "top5_correct": self.top_correct[5],
            "top10_correct": self.top_correct[10],
            "entropy_sum": self.entropy_sum,
            "true_probability_sum": self.true_probability_sum,
            "token_nll_histogram": {
                "edges": self.nll_edges.tolist(),
                "counts": self.token_nll_hist.tolist(),
                "count": int(self.token_nll_hist.sum().item()) + self.token_nll_overflow,
                "overflow": self.token_nll_overflow,
            },
            "sequence_nll_histogram": {
                "edges": self.nll_edges.tolist(),
                "counts": self.sequence_nll_hist.tolist(),
                "count": int(self.sequence_nll_hist.sum().item()) + self.sequence_nll_overflow,
                "overflow": self.sequence_nll_overflow,
            },
            "ece_edges": self.ece_edges.tolist(),
            "ece_count": self.ece_count.tolist(),
            "ece_confidence_sum": self.ece_confidence_sum.tolist(),
            "ece_correct_count": self.ece_correct_count.tolist(),
        }


class OutputSimilarityMetricAccumulator:
    """One deterministic all-expert sample per layer with global-mergeable sums."""

    def __init__(
        self,
        *,
        sample_tokens_per_rank: int,
        sample_seed: int = 0,
        output_similarity_level: int = 1,
        norm_quantile_percents: Iterable[int] = (1, 5, 25, 50, 75, 95, 99),
        canonical_layers: Iterable[int | str] | None = None,
    ) -> None:
        if sample_tokens_per_rank <= 0:
            raise ValueError("PES sample tokens per rank must be positive")
        self.sample_tokens_per_rank = int(sample_tokens_per_rank)
        self.sample_seed = int(sample_seed)
        self.output_similarity_level = int(output_similarity_level)
        if self.output_similarity_level not in {1, 2}:
            raise ValueError("output-similarity level must be one or two")
        self.norm_quantile_percents = tuple(int(value) for value in norm_quantile_percents)
        if (
            not self.norm_quantile_percents
            or len(set(self.norm_quantile_percents)) != len(self.norm_quantile_percents)
            or any(value <= 0 or value >= 100 for value in self.norm_quantile_percents)
        ):
            raise ValueError("output-norm quantile percents must be unique and inside zero to one hundred")
        self._records: dict[int, dict[str, Any]] = {}
        self._raw_output_chunks: dict[int, list[torch.Tensor]] = {}
        self._canonical_layers = (
            None
            if canonical_layers is None
            else tuple(sorted({int(value) for value in canonical_layers}))
        )
        self._layer_shapes: dict[int, tuple[int, int]] = {}
        self.level2_global_metrics_per_layer: dict[str, dict[str, Any]] = {}

    @torch.no_grad()
    def update(
        self,
        *,
        layer: int,
        moe_layer: Any,
        hidden_states: torch.Tensor,
        apply_activation: Callable[[torch.Tensor, Any], torch.Tensor],
        sample_identities: list[str] | None = None,
        required_sample_identities: list[str] | None = None,
        required_sample_rows: torch.Tensor | Iterable[int] | None = None,
    ) -> tuple[float, int] | None:
        layer = int(layer)
        flat = hidden_states.detach().reshape(-1, hidden_states.shape[-1])
        materialization_row = flat[:1]
        if required_sample_rows is not None:
            if sample_identities is not None or required_sample_identities is None:
                raise ValueError("direct PES sample rows require only their identities")
            identities = [str(value) for value in required_sample_identities]
        elif sample_identities is None:
            identities = [f"rank_local_flat:{index}" for index in range(flat.shape[0])]
        else:
            identities = list(sample_identities)
            if len(identities) != flat.shape[0]:
                raise ValueError("PES sample identities do not align with hidden-state tokens")
        take = (
            len(identities)
            if required_sample_rows is not None
            else min(self.sample_tokens_per_rank, int(flat.shape[0]))
        )
        if take <= 0 and required_sample_rows is None:
            raise ValueError("PES received no hidden-state tokens")
        if required_sample_rows is not None:
            rows = torch.as_tensor(required_sample_rows, dtype=torch.long).flatten()
            if (
                rows.numel() != take
                or rows.numel() != torch.unique(rows).numel()
                or len(identities) != take
                or len(identities) != len(set(identities))
                or bool((rows < 0).any().item())
                or bool((rows >= flat.shape[0]).any().item())
            ):
                raise ValueError("required PES sample rows are invalid")
            flat = flat.index_select(0, rows.to(flat.device))
        elif required_sample_identities is not None:
            required = [str(value) for value in required_sample_identities]
            if len(required) != take or len(required) != len(set(required)):
                raise ValueError("required PES identity count does not match the sample contract")
            position_by_identity = {identity: index for index, identity in enumerate(identities)}
            if any(identity not in position_by_identity for identity in required):
                raise ValueError("required PES identity is absent from this batch")
            indices = torch.tensor(
                [position_by_identity[identity] for identity in required],
                device=flat.device,
                dtype=torch.long,
            )
            flat = flat.index_select(0, indices)
            identities = required
        elif take < flat.shape[0]:
            selected = sorted(
                random.Random(f"{self.sample_seed}:{layer}").sample(
                    range(flat.shape[0]), take
                )
            )
            indices = torch.tensor(selected, device=flat.device, dtype=torch.long)
            flat = flat.index_select(0, indices)
            identities = [identities[index] for index in selected]
        expert_count = int(moe_layer.num_experts)
        if expert_count < 2:
            raise ValueError("PES requires at least two experts")
        hidden_size = int(moe_layer.c_proj.weight.shape[-2])
        layer_shape = (expert_count, hidden_size)
        previous_shape = self._layer_shapes.get(layer)
        if previous_shape is not None and previous_shape != layer_shape:
            raise ValueError("PES expert or hidden shape changed across validation batches")
        self._layer_shapes[layer] = layer_shape
        normalized_outputs = []
        raw_outputs = []
        norm_sum = torch.zeros(expert_count, device=flat.device, dtype=torch.float64)
        norm_sq_sum = torch.zeros_like(norm_sum)
        compute_flat = flat if take else materialization_row
        for expert in range(expert_count):
            hidden = torch.nn.functional.linear(
                compute_flat,
                moe_layer.c_fc.weight[expert],
                None if moe_layer.c_fc.bias is None else moe_layer.c_fc.bias[expert],
            )
            hidden = apply_activation(hidden, moe_layer.activation_function)
            output = torch.nn.functional.linear(
                hidden,
                moe_layer.c_proj.weight[expert],
                None if moe_layer.c_proj.bias is None else moe_layer.c_proj.bias[expert],
            )
            if self.output_similarity_level == 2 and take:
                raw_outputs.append(output.detach().float())
            norms = torch.linalg.vector_norm(output.float(), dim=1)
            norm_sum[expert] = norms.sum(dtype=torch.float64)
            norm_sq_sum[expert] = norms.square().sum(dtype=torch.float64)
            normalized_outputs.append(
                torch.nn.functional.normalize(output.float(), dim=1, eps=1e-12)
            )
        if take == 0:
            return (0.0, 0)
        if self.output_similarity_level == 2:
            self._raw_output_chunks.setdefault(layer, []).append(
                torch.stack(raw_outputs, dim=1).to("cpu")
            )
        stacked = torch.stack(normalized_outputs, dim=1)
        output_feature_sum = stacked.sum(dim=0, dtype=torch.float64)
        output_feature_sq_sum = stacked.square().sum(dim=0, dtype=torch.float64)
        cosine_sum = torch.einsum("ned,nfd->ef", stacked, stacked).to(torch.float64)
        diagonal = cosine_sum.diagonal().sum()
        numerator = float((cosine_sum.sum() - diagonal).item())
        denominator = take * expert_count * (expert_count - 1)
        headline = (numerator / denominator, take)
        record = {
            "sample_token_count": take,
            "cosine_sum_matrix": cosine_sum.cpu().tolist(),
            "pes_numerator": numerator,
            "pes_denominator": denominator,
            "output_norm_sum_per_expert": norm_sum.cpu().tolist(),
            "output_norm_sq_sum_per_expert": norm_sq_sum.cpu().tolist(),
            "output_feature_sum_per_expert": output_feature_sum.cpu().tolist(),
            "output_feature_sq_sum_per_expert": output_feature_sq_sum.cpu().tolist(),
            "selection_rule": "seeded_without_replacement_first_fixed_validation_sequences",
            "sample_seed": self.sample_seed,
            "sample_identities": identities,
        }
        previous = self._records.get(layer)
        if previous is None:
            self._records[layer] = record
        else:
            if (
                previous["selection_rule"] != record["selection_rule"]
                or int(previous["sample_seed"]) != int(record["sample_seed"])
            ):
                raise ValueError("PES sample contract changed across validation batches")
            combined_identities = list(previous["sample_identities"]) + identities
            if len(combined_identities) != len(set(combined_identities)):
                raise ValueError("PES sample identity repeated across validation batches")
            for field in (
                "cosine_sum_matrix",
                "output_norm_sum_per_expert",
                "output_norm_sq_sum_per_expert",
                "output_feature_sum_per_expert",
                "output_feature_sq_sum_per_expert",
            ):
                record[field] = (
                    torch.as_tensor(previous[field], dtype=torch.float64)
                    + torch.as_tensor(record[field], dtype=torch.float64)
                ).tolist()
            record["sample_token_count"] += int(previous["sample_token_count"])
            record["pes_numerator"] += float(previous["pes_numerator"])
            record["pes_denominator"] += int(previous["pes_denominator"])
            record["sample_identities"] = combined_identities
            self._records[layer] = record
        return headline

    @torch.no_grad()
    def _finalize_level2_layer(
        self,
        layer: int,
        record: Mapping[str, Any] | None,
        layer_shape: tuple[int, int],
    ) -> dict[str, Any]:
        chunks = self._raw_output_chunks.get(layer, [])
        local_outputs = (
            torch.cat(chunks, dim=0)
            if chunks
            else torch.zeros((0, *layer_shape), dtype=torch.float32)
        )
        local_identities = (
            [] if record is None else list(map(str, record["sample_identities"]))
        )
        if local_outputs.shape[0] != len(local_identities) or local_outputs.ndim != 3:
            raise ValueError("raw all-expert outputs differ from their sample identities")
        distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
        world_size = torch.distributed.get_world_size() if distributed else 1
        identity_shards: list[Any] = [None] * world_size
        if distributed:
            torch.distributed.all_gather_object(identity_shards, local_identities)
        else:
            identity_shards[0] = local_identities
        device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
        local_count = torch.tensor([len(local_identities)], device=device, dtype=torch.int64)
        gathered_counts = [torch.zeros_like(local_count) for _ in range(world_size)]
        if distributed:
            torch.distributed.all_gather(gathered_counts, local_count)
        else:
            gathered_counts[0].copy_(local_count)
        counts = [int(value.item()) for value in gathered_counts]
        max_count = max(counts)
        local_device_outputs = local_outputs.to(device)
        padded = torch.zeros(
            (max_count, *local_device_outputs.shape[1:]),
            device=device,
            dtype=local_device_outputs.dtype,
        )
        padded[: local_device_outputs.shape[0]].copy_(local_device_outputs)
        gathered_outputs = [torch.empty_like(padded) for _ in range(world_size)]
        if distributed:
            torch.distributed.all_gather(gathered_outputs, padded)
        else:
            gathered_outputs[0].copy_(padded)
        identities = [identity for shard in identity_shards for identity in shard]
        outputs = torch.cat(
            [shard[:count] for shard, count in zip(gathered_outputs, counts, strict=True)],
            dim=0,
        )
        order = sorted(
            range(len(identities)), key=lambda index: _canonical_global_probe_identity_key(identities[index])
        )
        identities = [identities[index] for index in order]
        outputs = outputs.index_select(0, torch.tensor(order, device=device, dtype=torch.long))
        if len(identities) != len(set(identities)):
            raise ValueError("Level-2 all-expert sample identities are duplicated")
        sample_count, expert_count, hidden_size = map(int, outputs.shape)
        if sample_count <= 1:
            raise ValueError("Level-2 covariance requires at least two shared-probe tokens")
        norms = torch.linalg.vector_norm(outputs, dim=2)
        quantile_fractions = torch.tensor(
            self.norm_quantile_percents, device=device, dtype=outputs.dtype
        ).div_(100)
        norm_quantiles = torch.quantile(norms, quantile_fractions, dim=0).T
        rank_limit = min(hidden_size, sample_count - 1)
        numerical_ranks: list[int] = []
        effective_ranks: list[float] = []
        stable_ranks: list[float] = []
        spectra: list[list[float]] = []
        centered_mean_max_abs: list[float] = []
        for expert in range(expert_count):
            centered = outputs[:, expert, :] - outputs[:, expert, :].mean(dim=0, keepdim=True)
            centered_mean_max_abs.append(float(centered.mean(dim=0).abs().max().item()))
            singular = torch.linalg.svdvals(centered)
            covariance_singular = singular.square().div(sample_count)[:rank_limit]
            largest = covariance_singular[0]
            tolerance = max(sample_count, hidden_size) * torch.finfo(outputs.dtype).eps * largest
            numerical_ranks.append(int((covariance_singular > tolerance).sum().item()))
            mass = covariance_singular / covariance_singular.sum().clamp_min(
                torch.finfo(outputs.dtype).tiny
            )
            effective_ranks.append(float(torch.exp(-(mass * mass.clamp_min(torch.finfo(outputs.dtype).tiny).log()).sum()).item()))
            stable_ranks.append(
                float(
                    (covariance_singular.square().sum() / largest.square().clamp_min(torch.finfo(outputs.dtype).tiny)).item()
                )
            )
            spectra.append(covariance_singular.to("cpu", torch.float64).tolist())
        return {
            "sample_token_count": sample_count,
            "sample_identities": identities,
            "output_norm_quantile_percents": list(self.norm_quantile_percents),
            "output_norm_quantiles_per_expert": norm_quantiles.to("cpu", torch.float64).tolist(),
            "raw_output_covariance_numerical_rank_per_expert": numerical_ranks,
            "raw_output_covariance_effective_rank_per_expert": effective_ranks,
            "raw_output_covariance_stable_rank_per_expert": stable_ranks,
            "raw_output_covariance_singular_values_per_expert": spectra,
            "raw_output_covariance_rank_limit": rank_limit,
            "raw_output_covariance_rank_limited_by_probe": sample_count <= hidden_size,
            "raw_output_covariance_spectrum_representation": "descending_population_covariance_singular_values_through_rank_limit",
            "raw_output_covariance_construction": "center_raw_outputs_then_X_transpose_X_divide_population",
            "centered_output_mean_max_abs_per_expert": centered_mean_max_abs,
        }

    def finalize(self) -> dict[str, Any]:
        records = {str(layer): record for layer, record in sorted(self._records.items())}
        if self.output_similarity_level == 2:
            distributed = (
                torch.distributed.is_available() and torch.distributed.is_initialized()
            )
            world_size = torch.distributed.get_world_size() if distributed else 1
            shape_shards: list[Any] = [None] * world_size
            local_shapes = {
                str(layer): list(shape) for layer, shape in sorted(self._layer_shapes.items())
            }
            if distributed:
                torch.distributed.all_gather_object(shape_shards, local_shapes)
            else:
                shape_shards[0] = local_shapes
            layer_schedule = (
                self._canonical_layers
                if self._canonical_layers is not None
                else tuple(
                    sorted(
                        {
                            int(layer)
                            for shard in shape_shards
                            for layer in shard
                        }
                    )
                )
            )
            expected_layer_keys = {str(layer) for layer in layer_schedule}
            if not layer_schedule or any(set(shard) != expected_layer_keys for shard in shape_shards):
                raise ValueError("Level-2 layer shape schedule differs across ranks")
            layer_shapes: dict[int, tuple[int, int]] = {}
            for layer in layer_schedule:
                shapes = {
                    tuple(map(int, shard[str(layer)])) for shard in shape_shards
                }
                if len(shapes) != 1:
                    raise ValueError("Level-2 expert or hidden shape differs across ranks")
                layer_shapes[layer] = next(iter(shapes))
            self.level2_global_metrics_per_layer = {}
            for layer in layer_schedule:
                level2 = self._finalize_level2_layer(
                    layer, self._records.get(layer), layer_shapes[layer]
                )
                if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
                    self.level2_global_metrics_per_layer[str(layer)] = level2
        self._raw_output_chunks.clear()
        return records


@dataclass(frozen=True)
class DispatchObservation:
    layer: int | None
    token_indices: Any
    expert_indices: Any
    router_scores: Any
    base_scores: Any = None
    selection_scores: Any = None
    score_convention: str | None = None
    router_inputs: Any = None


@contextmanager
def observe_typed_route_and_dispatch(
    *,
    route_owner: Any,
    route_attribute: str,
    dispatch_owner: Any,
    dispatch_attribute: str = "moe_general_routing_inputs",
    dispatch_kind: str = "routing_inputs",
    layer_getter: Callable[[], int | None],
    score_extractor: Callable[
        [tuple[Any, ...], dict[str, Any], Any], tuple[Any, Any, str | None]
    ],
    on_observation: Callable[[DispatchObservation], None],
    on_error: Callable[[BaseException], None] | None = None,
    on_route_input: Callable[[Any, torch.Tensor], None] | None = None,
) -> Iterator[None]:
    """Correlate one manifest-selected route call with its real dispatch."""
    original_route = getattr(route_owner, route_attribute, None)
    original_dispatch = getattr(dispatch_owner, dispatch_attribute, None)
    if not callable(original_route) or not callable(original_dispatch):
        raise RuntimeError("selected typed route or dispatch endpoint is unavailable")
    if dispatch_kind not in {"routing_inputs", "fused_topk_apply"}:
        raise ValueError(f"unknown typed dispatch kind: {dispatch_kind!r}")
    active_dispatches: ContextVar[list[DispatchObservation] | None] = ContextVar(
        f"checkpoint_metric_{route_attribute}_dispatches", default=None
    )

    def record_or_raise(error: BaseException) -> None:
        if on_error is None:
            raise error
        on_error(error)

    def capture_routing_inputs(*args: Any, **kwargs: Any) -> Any:
        result = original_dispatch(*args, **kwargs)
        captured = active_dispatches.get()
        if captured is not None:
            try:
                captured.append(
                    DispatchObservation(
                        layer=layer_getter(),
                        token_indices=kwargs.get("token_indices"),
                        expert_indices=kwargs["expert_indices"],
                        router_scores=kwargs["router_scores"],
                        router_inputs=kwargs.get("x"),
                    )
                )
            except BaseException as error:
                record_or_raise(error)
        return result

    if dispatch_kind == "routing_inputs":
        dispatch_wrapper: Any = wraps(original_dispatch)(capture_routing_inputs)
    else:
        original_apply = getattr(original_dispatch, "apply", None)
        if not callable(original_apply):
            raise RuntimeError("selected fused Top-K endpoint has no callable apply")

        class FusedTopKProxy:
            @staticmethod
            def apply(*args: Any, **kwargs: Any) -> Any:
                result = original_apply(*args, **kwargs)
                captured = active_dispatches.get()
                if captured is not None:
                    try:
                        if not isinstance(result, tuple) or len(result) < 2:
                            raise RuntimeError(
                                "fused Top-K endpoint returned an invalid result"
                            )
                        logits = torch.as_tensor(args[0])
                        scores, indices = result[:2]
                        index_tensor = torch.as_tensor(indices)
                        token_indices = torch.arange(
                            index_tensor.shape[0],
                            device=index_tensor.device,
                            dtype=torch.int32,
                        ).unsqueeze(1).expand_as(index_tensor)
                        base_scores = torch.softmax(
                            logits, dim=-1, dtype=torch.float32
                        )
                        captured.append(
                            DispatchObservation(
                                layer=layer_getter(),
                                token_indices=token_indices,
                                expert_indices=indices,
                                router_scores=scores,
                                base_scores=base_scores,
                                selection_scores=base_scores,
                                score_convention=(
                                    "router_logits/derived_softmax_probabilities_with_"
                                    "authoritative_fused_topk"
                                ),
                            )
                        )
                    except BaseException as error:
                        record_or_raise(error)
                return result

        dispatch_wrapper = FusedTopKProxy

    @wraps(original_route)
    def route_wrapper(*args: Any, **kwargs: Any) -> Any:
        if on_route_input is not None:
            try:
                inputs = signature(original_route).bind(*args, **kwargs).arguments
                on_route_input(inputs["moe"], inputs["hidden_states"])
            except BaseException as error:
                record_or_raise(error)
        captured: list[DispatchObservation] = []
        token = active_dispatches.set(captured)
        try:
            result = original_route(*args, **kwargs)
            try:
                if len(captured) != 1:
                    raise RuntimeError(
                        "typed route call must contain exactly one authoritative dispatch; "
                        f"observed {len(captured)}"
                    )
                pending = captured[0]
                if dispatch_kind == "fused_topk_apply":
                    base_scores = pending.base_scores
                    selection_scores = pending.selection_scores
                    score_convention = pending.score_convention
                    hidden_states = kwargs.get("hidden_states")
                    router_inputs = (
                        hidden_states.reshape(-1, hidden_states.shape[-1])
                        if isinstance(hidden_states, torch.Tensor)
                        else None
                    )
                else:
                    base_scores, selection_scores, score_convention = score_extractor(
                        args, kwargs, result
                    )
                    router_inputs = pending.router_inputs
                on_observation(
                    DispatchObservation(
                        layer=pending.layer,
                        token_indices=pending.token_indices,
                        expert_indices=pending.expert_indices,
                        router_scores=pending.router_scores,
                        base_scores=base_scores,
                        selection_scores=selection_scores,
                        score_convention=score_convention,
                        router_inputs=router_inputs,
                    )
                )
            except BaseException as error:
                record_or_raise(error)
            return result
        finally:
            active_dispatches.reset(token)

    setattr(dispatch_owner, dispatch_attribute, dispatch_wrapper)
    setattr(route_owner, route_attribute, route_wrapper)
    try:
        yield
    finally:
        route_changed = getattr(route_owner, route_attribute) is not route_wrapper
        dispatch_changed = getattr(dispatch_owner, dispatch_attribute) is not dispatch_wrapper
        setattr(route_owner, route_attribute, original_route)
        setattr(dispatch_owner, dispatch_attribute, original_dispatch)
        if route_changed:
            record_or_raise(
                RuntimeError("selected typed route endpoint changed before restore")
            )
        if dispatch_changed:
            record_or_raise(
                RuntimeError("selected family dispatch endpoint changed before restore")
            )


@dataclass(frozen=True)
class _EncodedGroupLabels:
    values: tuple[str | int, ...]
    keys: tuple[str | int, ...]
    inverse: torch.Tensor
    token_counts: torch.Tensor

    def __iter__(self):
        return iter(self.values)

    def __len__(self) -> int:
        return len(self.values)


def _encode_group_labels(labels: Iterable[str | int]) -> _EncodedGroupLabels:
    values = tuple(labels)
    if values and all(
        isinstance(value, int) and not isinstance(value, bool) for value in values
    ):
        unique, inverse = torch.unique(
            torch.tensor(values, dtype=torch.int64), sorted=True, return_inverse=True
        )
        keys: tuple[str | int, ...] = tuple(int(value) for value in unique.tolist())
    else:
        ids: dict[str, int] = {}
        ordered: list[str | int] = []
        encoded: list[int] = []
        for value in values:
            key = str(value)
            if key not in ids:
                ids[key] = len(ordered)
                ordered.append(key)
            encoded.append(ids[key])
        keys = tuple(ordered)
        inverse = torch.tensor(encoded, dtype=torch.int64)
    return _EncodedGroupLabels(
        values=values,
        keys=keys,
        inverse=inverse,
        token_counts=torch.bincount(inverse, minlength=len(keys)),
    )


def _grouped_expert_counts(
    labels: Iterable[str | int] | _EncodedGroupLabels,
    indices: torch.Tensor,
    *,
    num_experts: int,
) -> tuple[list[str | int], torch.Tensor, torch.Tensor]:
    encoded = labels if isinstance(labels, _EncodedGroupLabels) else _encode_group_labels(labels)
    routes = torch.as_tensor(indices, dtype=torch.int64, device="cpu")
    if routes.ndim != 2 or len(encoded.values) != routes.shape[0] or num_experts <= 0:
        raise ValueError("group labels and dispatch routes must align")
    if torch.any(routes < 0) or torch.any(routes >= num_experts):
        raise ValueError("grouped dispatch route is out of range")
    group_count = len(encoded.keys)
    combined = (
        encoded.inverse.repeat_interleave(routes.shape[1]) * num_experts
        + routes.flatten()
    )
    counts = torch.bincount(
        combined, minlength=group_count * num_experts
    ).reshape(group_count, num_experts)
    return list(encoded.keys), counts, encoded.token_counts


def _deterministic_histogram_counts(
    values: torch.Tensor,
    *,
    bins: int,
    minimum: float,
    maximum: float,
) -> torch.Tensor:
    valid = values[
        torch.isfinite(values) & (values >= minimum) & (values <= maximum)
    ]
    indices = torch.floor(
        (valid.to(torch.float32) - minimum) * bins / (maximum - minimum)
    ).to(torch.int64)
    return torch.bincount(indices.clamp_(0, bins - 1), minlength=bins)


def _sum_unit_router_inputs_by_expert(
    router_inputs: torch.Tensor,
    expert_indices: torch.Tensor,
    *,
    num_experts: int,
) -> torch.Tensor:
    inputs = torch.as_tensor(router_inputs).detach()
    routes = torch.as_tensor(expert_indices, device=inputs.device, dtype=torch.int64)
    if inputs.ndim != 2 or routes.ndim != 2 or inputs.shape[0] != routes.shape[0]:
        raise ValueError("router inputs and expert assignments must align")
    if num_experts <= 0 or torch.any(routes < 0) or torch.any(routes >= num_experts):
        raise ValueError("router input expert assignment is out of range")
    directions = torch.nn.functional.normalize(inputs.float(), dim=1)
    sums = torch.zeros(
        (num_experts, directions.shape[1]),
        device=directions.device,
        dtype=directions.dtype,
    )
    for slot in range(routes.shape[1]):
        sums.index_add_(0, routes[:, slot], directions)
    return sums


class FrozenValidationMetricAccumulator:
    """CPU owner for mergeable actual-dispatch sufficient statistics."""

    def __init__(
        self,
        *,
        num_experts: int,
        window_tokens: Iterable[int],
        histogram_contract: Mapping[str, Mapping[str, float | int]] | None = None,
        pattern_sample_tokens: int = 1024,
        population_store_path: str | Path | None = None,
    ) -> None:
        if num_experts <= 0:
            raise ValueError("num_experts must be positive")
        windows = tuple(sorted({int(value) for value in window_tokens}))
        if not windows or any(value <= 0 for value in windows):
            raise ValueError("window sizes must be positive")
        self.num_experts = int(num_experts)
        self.window_tokens = windows
        self.histogram_contract = histogram_contract
        if pattern_sample_tokens <= 0:
            raise ValueError("pattern_sample_tokens must be positive")
        self.pattern_sample_tokens = int(pattern_sample_tokens)
        self._population_store_path = (
            None if population_store_path is None else Path(population_store_path)
        )
        self._population_store: sqlite3.Connection | None = None
        if self._population_store_path is not None:
            self._population_store_path.parent.mkdir(parents=True, exist_ok=True)
            if self._population_store_path.exists():
                raise FileExistsError(self._population_store_path)
            self._population_store = sqlite3.connect(
                self._population_store_path, check_same_thread=False
            )
            self._population_store.executescript(
                """
                CREATE TABLE documents (
                    layer INTEGER NOT NULL,
                    document_id TEXT NOT NULL,
                    category TEXT NOT NULL,
                    expert INTEGER NOT NULL,
                    count INTEGER NOT NULL,
                    PRIMARY KEY (layer, document_id, expert)
                );
                CREATE TABLE document_categories (
                    layer INTEGER NOT NULL,
                    document_id TEXT NOT NULL,
                    category TEXT NOT NULL,
                    PRIMARY KEY (layer, document_id)
                );
                CREATE TABLE sequence_tokens (
                    layer INTEGER NOT NULL,
                    sequence_id INTEGER NOT NULL,
                    token_count INTEGER NOT NULL,
                    PRIMARY KEY (layer, sequence_id)
                );
                CREATE TABLE sequence_counts (
                    layer INTEGER NOT NULL,
                    sequence_id INTEGER NOT NULL,
                    expert INTEGER NOT NULL,
                    count INTEGER NOT NULL,
                    PRIMARY KEY (layer, sequence_id, expert)
                );
                CREATE TABLE lexical_counts (
                    layer INTEGER NOT NULL,
                    token_id INTEGER NOT NULL,
                    expert INTEGER NOT NULL,
                    count INTEGER NOT NULL,
                    PRIMARY KEY (layer, token_id, expert)
                );
                """
            )
        self._population_write_queue: queue.Queue[tuple[Any, ...] | None] | None = None
        self._population_write_thread: threading.Thread | None = None
        self._population_write_error: BaseException | None = None
        self._expert_counts: dict[int, torch.Tensor] = {}
        self._gain_sums: dict[int, torch.Tensor] = {}
        self._pair_counts: dict[int, torch.Tensor] = {}
        self._routed_tokens: dict[int, int] = {}
        self._top_k: dict[int, int] = {}
        self._category_counts: dict[int, dict[str, torch.Tensor]] = {}
        self._document_counts: dict[int, dict[str, torch.Tensor]] = {}
        self._document_categories: dict[int, dict[str, str]] = {}
        self._control_counts: dict[str, dict[int, dict[str, torch.Tensor]]] = {}
        self._sequence_counts: dict[int, dict[int, torch.Tensor]] = {}
        self._sequence_token_counts: dict[int, dict[int, int]] = {}
        self._window_counts: dict[int, dict[int, list[torch.Tensor]]] = {}
        self._window_pending: dict[int, dict[int, list[torch.Tensor]]] = {}
        self._routing_raw: dict[int, dict[str, Any]] = {}
        self._pattern_identities: tuple[str, ...] | None = None
        self._active_pattern_batch_identities: tuple[str, ...] | None = None
        self._active_pattern_routes: dict[int, torch.Tensor] = {}
        self._pattern_routes: dict[int, torch.Tensor] = {}
        self._pattern_router_inputs: dict[int, torch.Tensor] = {}
        self._layer_pair_agreement: dict[str, dict[str, int]] = {}

    def close_population_store(self, *, remove: bool = False) -> None:
        self._finish_population_writes()
        if self._population_store is not None:
            self._population_store.close()
            self._population_store = None
        if remove and self._population_store_path is not None:
            self._population_store_path.unlink(missing_ok=True)

    def _ensure_population_writer(self) -> None:
        if self._population_store is None:
            raise RuntimeError("population store is closed")
        if self._population_write_queue is None:
            self._population_write_queue = queue.Queue(maxsize=64)

            def consume() -> None:
                assert self._population_write_queue is not None
                while True:
                    item = self._population_write_queue.get()
                    try:
                        if item is None:
                            return
                        if self._population_write_error is None:
                            try:
                                if item[0] == "observation":
                                    self._consume_population_observation(item[1])
                                else:
                                    raise RuntimeError("unknown population writer operation")
                            except BaseException as error:
                                self._population_write_error = error
                    finally:
                        self._population_write_queue.task_done()

            self._population_write_thread = threading.Thread(
                target=consume,
                name="anonymous-moe-population-writer",
                daemon=True,
            )
            self._population_write_thread.start()

    def _enqueue_population_observation(self, observation: dict[str, Any]) -> None:
        self._ensure_population_writer()
        if self._population_write_error is not None:
            raise RuntimeError("population writer failed") from self._population_write_error
        assert self._population_write_queue is not None
        self._population_write_queue.put(("observation", observation))

    def _consume_population_observation(self, observation: Mapping[str, Any]) -> None:
        assert self._population_store is not None
        layer = int(observation["layer"])
        indices = torch.as_tensor(observation["indices"], dtype=torch.int64)
        categories = observation.get("categories")
        document_ids = observation.get("document_ids")
        if document_ids is not None and categories is not None:
            document_keys, document_counts, _ = _grouped_expert_counts(
                document_ids, indices, num_experts=self.num_experts
            )
            category_values = (
                categories.values
                if isinstance(categories, _EncodedGroupLabels)
                else tuple(categories)
            )
            document_values = (
                document_ids.values
                if isinstance(document_ids, _EncodedGroupLabels)
                else tuple(document_ids)
            )
            category_by_document: dict[str, str] = {}
            for document_id, category in zip(
                document_values, category_values, strict=True
            ):
                key = str(document_id)
                value = str(category)
                previous = category_by_document.setdefault(key, value)
                if previous != value:
                    raise ValueError("one D003 document maps to multiple categories")
            self._population_store.executemany(
                """
                INSERT INTO document_categories(layer, document_id, category)
                VALUES (?, ?, ?)
                ON CONFLICT(layer, document_id) DO UPDATE SET
                    category = CASE
                        WHEN category = excluded.category THEN category
                        ELSE NULL
                    END
                """,
                [
                    (layer, str(document_id), category_by_document[str(document_id)])
                    for document_id in document_keys
                ],
            )
            nonzero = document_counts.nonzero(as_tuple=False)
            self._population_store.executemany(
                """
                INSERT INTO documents(layer, document_id, category, expert, count)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(layer, document_id, expert) DO UPDATE SET
                    count = count + excluded.count,
                    category = category
                """,
                [
                    (
                        layer,
                        str(document_keys[int(group)]),
                        category_by_document[str(document_keys[int(group)])],
                        int(expert),
                        int(document_counts[group, expert]),
                    )
                    for group, expert in nonzero.tolist()
                ],
            )

        sequence_ids = observation.get("global_sequence_ids")
        if sequence_ids is not None:
            sequence_keys, grouped_counts, grouped_tokens = _grouped_expert_counts(
                sequence_ids, indices, num_experts=self.num_experts
            )
            self._population_store.executemany(
                """
                INSERT INTO sequence_tokens(layer, sequence_id, token_count)
                VALUES (?, ?, ?)
                ON CONFLICT(layer, sequence_id) DO UPDATE SET
                    token_count = token_count + excluded.token_count
                """,
                [
                    (layer, int(sequence_id), int(tokens))
                    for sequence_id, tokens in zip(
                        sequence_keys, grouped_tokens, strict=True
                    )
                ],
            )
            nonzero = grouped_counts.nonzero(as_tuple=False)
            self._population_store.executemany(
                """
                INSERT INTO sequence_counts(layer, sequence_id, expert, count)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(layer, sequence_id, expert) DO UPDATE SET
                    count = count + excluded.count
                """,
                [
                    (
                        layer,
                        int(sequence_keys[int(group)]),
                        int(expert),
                        int(grouped_counts[group, expert]),
                    )
                    for group, expert in nonzero.tolist()
                ],
            )

        lexical_ids = observation.get("token_ids")
        if lexical_ids is not None:
            token_keys, token_counts, _ = _grouped_expert_counts(
                lexical_ids, indices, num_experts=self.num_experts
            )
            nonzero = token_counts.nonzero(as_tuple=False)
            self._population_store.executemany(
                """
                INSERT INTO lexical_counts(layer, token_id, expert, count)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(layer, token_id, expert) DO UPDATE SET
                    count = count + excluded.count
                """,
                [
                    (
                        layer,
                        int(token_keys[int(group)]),
                        int(expert),
                        int(token_counts[group, expert]),
                    )
                    for group, expert in nonzero.tolist()
                ],
            )

    def _finish_population_writes(self) -> None:
        if self._population_write_queue is not None:
            self._population_write_queue.put(None)
            self._population_write_queue.join()
            assert self._population_write_thread is not None
            self._population_write_thread.join()
            self._population_write_queue = None
            self._population_write_thread = None
        if self._population_write_error is not None:
            error = self._population_write_error
            self._population_write_error = None
            raise RuntimeError("population writer failed") from error

    def _group_add(
        self,
        owner: dict[int, dict[str, torch.Tensor]],
        layer: int,
        labels: Iterable[str] | _EncodedGroupLabels,
        indices: torch.Tensor,
    ) -> None:
        table = owner.setdefault(layer, {})
        ordered_labels, grouped, _ = _grouped_expert_counts(
            labels, indices, num_experts=self.num_experts
        )
        for label, counts in zip(ordered_labels, grouped, strict=True):
            key = str(label)
            table.setdefault(key, torch.zeros(self.num_experts, dtype=torch.int64)).add_(counts)

    def update_dispatch(
        self,
        *,
        layer: int,
        expert_indices: torch.Tensor,
        router_scores: torch.Tensor,
        categories: Iterable[str] | None = None,
        document_ids: Iterable[str] | None = None,
        global_sequence_ids: Iterable[int] | None = None,
        token_ids: Iterable[int] | None = None,
        base_scores: torch.Tensor | None = None,
        selection_scores: torch.Tensor | None = None,
        score_convention: str | None = None,
        score_activation: str = "unspecified",
        router_inputs: torch.Tensor | None = None,
        control_labels: Mapping[str, Iterable[str]] | None = None,
        token_identities: Iterable[str] | None = None,
        pattern_sample_identities: Iterable[str] | None = None,
        pattern_sample_rows: torch.Tensor | None = None,
    ) -> None:
        indices = torch.as_tensor(expert_indices).detach().to("cpu", torch.int64)
        gains = torch.as_tensor(router_scores).detach().to("cpu", torch.float64)
        if indices.ndim != 2 or gains.shape != indices.shape:
            raise ValueError("dispatch tensors must have identical [token, slot] shape")
        if torch.any(indices < 0) or torch.any(indices >= self.num_experts):
            raise ValueError("dispatch expert index is out of range")
        layer = int(layer)
        token_count, top_k = indices.shape
        existing_top_k = self._top_k.setdefault(layer, int(top_k))
        if existing_top_k != int(top_k):
            raise ValueError("top_k changed within one layer")
        self._routed_tokens[layer] = self._routed_tokens.get(layer, 0) + int(token_count)
        self._expert_counts.setdefault(layer, torch.zeros(self.num_experts, dtype=torch.int64)).add_(
            torch.bincount(indices.flatten(), minlength=self.num_experts)
        )
        self._gain_sums.setdefault(layer, torch.zeros(self.num_experts, dtype=torch.float64)).scatter_add_(
            0, indices.flatten(), gains.flatten()
        )
        pair_counts = self._pair_counts.setdefault(
            layer, torch.zeros((self.num_experts, self.num_experts), dtype=torch.int64)
        )
        for left_slot in range(top_k):
            for right_slot in range(left_slot + 1, top_k):
                left = torch.minimum(indices[:, left_slot], indices[:, right_slot])
                right = torch.maximum(indices[:, left_slot], indices[:, right_slot])
                combined = left * self.num_experts + right
                pair_counts += torch.bincount(
                    combined, minlength=self.num_experts * self.num_experts
                ).reshape(self.num_experts, self.num_experts)

        def record_pattern_sample(
            sample_rows: torch.Tensor, identities: tuple[str, ...]
        ) -> None:
            rows = torch.as_tensor(sample_rows, dtype=torch.int64, device="cpu")
            if rows.numel() == 0 and not identities:
                return
            if (
                rows.ndim != 1
                or not identities
                or len(identities) > self.pattern_sample_tokens
                or len(identities) != len(set(identities))
                or len(rows) != len(identities)
                or len(rows) != len(torch.unique(rows))
                or torch.any(rows < 0)
                or torch.any(rows >= token_count)
            ):
                raise ValueError("direct routing-pattern sample rows are invalid")
            if self._active_pattern_batch_identities != identities:
                existing_identities = self._pattern_identities or ()
                if set(existing_identities).intersection(identities):
                    raise ValueError("routing-pattern identity repeated across validation batches")
                self._pattern_identities = existing_identities + identities
                self._active_pattern_batch_identities = identities
                self._active_pattern_routes = {}
            sampled_indices = indices.index_select(0, rows)
            if layer in self._active_pattern_routes:
                raise ValueError("one sampled dispatch per layer and batch is required")
            for previous_layer, previous_indices in self._active_pattern_routes.items():
                if previous_indices.shape != sampled_indices.shape:
                    raise ValueError("sampled layers changed Top-K shape")
                previous_sorted = previous_indices.sort(dim=1).values
                sorted_indices = sampled_indices.sort(dim=1).values
                identical = int(
                    (previous_sorted == sorted_indices).all(dim=1).sum().item()
                )
                shared = int(
                    (previous_indices.unsqueeze(2) == sampled_indices.unsqueeze(1))
                    .any(dim=2)
                    .sum()
                    .item()
                )
                key = f"{previous_layer}->{layer}"
                target = self._layer_pair_agreement.setdefault(
                    key,
                    {
                        "tokens": 0,
                        "identical_topk_sets": 0,
                        "shared_assignments": 0,
                        "assignment_denominator": 0,
                    },
                )
                target["tokens"] += len(identities)
                target["identical_topk_sets"] += identical
                target["shared_assignments"] += shared
                target["assignment_denominator"] += len(identities) * top_k
            self._active_pattern_routes[layer] = sampled_indices.clone()
            if layer in self._pattern_routes:
                self._pattern_routes[layer] = torch.cat(
                    (self._pattern_routes[layer], sampled_indices), dim=0
                )
            else:
                self._pattern_routes[layer] = sampled_indices.clone()

        if pattern_sample_rows is not None:
            if pattern_sample_identities is None:
                raise ValueError("direct routing-pattern rows require stable identities")
            record_pattern_sample(
                pattern_sample_rows,
                tuple(str(value) for value in pattern_sample_identities),
            )

        if token_identities is not None:
            identities = tuple(str(value) for value in token_identities)
            if len(identities) != token_count or len(set(identities)) != token_count:
                raise ValueError("stable token identities must be unique and align with routed tokens")
            if self._pattern_identities is None:
                if pattern_sample_identities is None:
                    self._pattern_identities = identities[: self.pattern_sample_tokens]
                else:
                    required = tuple(str(value) for value in pattern_sample_identities)
                    if (
                        not required
                        or len(required) > self.pattern_sample_tokens
                        or len(required) != len(set(required))
                        or any(identity not in identities for identity in required)
                    ):
                        raise ValueError("required routing-pattern identities are invalid")
                    self._pattern_identities = required
            row_by_identity = {identity: row for row, identity in enumerate(identities)}
            required_for_batch = (
                tuple(map(str, pattern_sample_identities))
                if pattern_sample_identities is not None
                else self._active_pattern_batch_identities or ()
            )
            if required_for_batch and all(identity in row_by_identity for identity in required_for_batch):
                sample_rows = torch.tensor(
                    [row_by_identity[identity] for identity in required_for_batch],
                    dtype=torch.int64,
                )
                pattern_sample_rows = sample_rows
                record_pattern_sample(sample_rows, required_for_batch)

        supplied = (base_scores is not None, selection_scores is not None, score_convention is not None)
        if any(supplied) and not all(supplied):
            raise ValueError("full routing scores and score convention must be supplied together")
        if all(supplied):
            if self.histogram_contract is None:
                raise ValueError("full routing scores require the canonical histogram contract")
            base = torch.as_tensor(base_scores).detach()
            selection = torch.as_tensor(selection_scores).detach()
            if base.shape != (token_count, self.num_experts) or selection.shape != base.shape:
                raise ValueError("full routing score shape does not match authoritative dispatch")
            validation_checks: list[tuple[str, torch.Tensor]] = [
                (
                    "full routing scores must be finite",
                    torch.isfinite(base).all() & torch.isfinite(selection).all(),
                )
            ]
            sorted_selection = selection.sort(dim=1, descending=True).values
            margins = sorted_selection[:, top_k - 1] - sorted_selection[:, top_k]
            shadow = base.topk(top_k, dim=1).indices
            actual_gpu = torch.as_tensor(expert_indices, device=base.device, dtype=torch.int64)
            actual_membership = torch.zeros_like(base, dtype=torch.bool)
            shadow_membership = torch.zeros_like(base, dtype=torch.bool)
            actual_membership.scatter_(1, actual_gpu, True)
            shadow_membership.scatter_(1, shadow, True)
            changed = (actual_membership & ~shadow_membership).sum()
            gain_sums = torch.as_tensor(router_scores, device=base.device).reshape(
                token_count, top_k
            ).sum(dim=1)
            selected_gains = torch.as_tensor(
                router_scores, device=base.device, dtype=torch.float64
            ).reshape(token_count, top_k)
            validation_checks.append(
                (
                    "selected gains must be nonnegative with positive token sums",
                    (selected_gains >= 0).all() & (gain_sums > 0).all(),
                )
            )
            normalized_gains = selected_gains / selected_gains.sum(dim=1, keepdim=True)
            selected_gain_entropy = -(
                normalized_gains
                * normalized_gains.clamp_min(torch.finfo(torch.float64).tiny).log()
            ).sum(dim=1)
            activation = str(score_activation)
            if activation not in {
                "sigmoid",
                "sigmoid_probabilities",
                "softmax",
                "softmax_logits",
                "softmax_probabilities",
                "cosine",
                "unspecified",
            }:
                raise ValueError("score activation is unsupported")
            table = self._routing_raw.setdefault(
                layer,
                {
                    "score_convention": str(score_convention),
                    "score_activation": activation,
                    "score_sum_per_expert": torch.zeros(self.num_experts, dtype=torch.float64),
                    "score_sq_sum_per_expert": torch.zeros(self.num_experts, dtype=torch.float64),
                    "selection_score_sum_per_expert": torch.zeros(
                        self.num_experts, dtype=torch.float64
                    ),
                    "selection_score_sq_sum_per_expert": torch.zeros(
                        self.num_experts, dtype=torch.float64
                    ),
                    "score_count": 0,
                    "token_score_std_sum": 0.0,
                    "margin_sum": 0.0,
                    "margin_sq_sum": 0.0,
                    "margin_token_count": 0,
                    "gain_sum": 0.0,
                    "gain_sq_sum": 0.0,
                    "gain_token_count": 0,
                    "selected_gain_entropy_sum": 0.0,
                    "selected_gain_entropy_count": 0,
                    "activation_value_count": 0,
                    "activation_low_count": 0,
                    "activation_high_count": 0,
                    "softmax_max_sum": 0.0,
                    "softmax_selected_mass_sum": 0.0,
                    "softmax_normalized_entropy_sum": 0.0,
                    "unbiased_shadow_counts": torch.zeros(self.num_experts, dtype=torch.int64),
                    "override_changed_slots": 0,
                    "override_slot_denominator": 0,
                    "histograms": {},
                },
            )
            if table["score_convention"] != str(score_convention):
                raise ValueError("score convention changed within one layer")
            if table["score_activation"] != activation:
                raise ValueError("score activation changed within one layer")
            float_scalars = [
                base.float().std(dim=1, unbiased=False).sum(dtype=torch.float64),
                margins.sum(dtype=torch.float64),
                margins.square().sum(dtype=torch.float64),
                gain_sums.sum(dtype=torch.float64),
                gain_sums.square().sum(dtype=torch.float64),
                selected_gain_entropy.sum(),
            ]
            low_count = torch.zeros((), device=base.device, dtype=torch.int64)
            high_count = torch.zeros((), device=base.device, dtype=torch.int64)
            softmax_scalars = [
                torch.zeros((), device=base.device, dtype=torch.float64)
                for _ in range(3)
            ]
            if activation in {"sigmoid", "sigmoid_probabilities", "cosine"}:
                if activation in {"sigmoid", "sigmoid_probabilities"}:
                    low_count = (base < 0.01).sum()
                    high_count = (base > 0.99).sum()
                else:
                    low_count = (base < -0.99).sum()
                    high_count = (base > 0.99).sum()
            elif activation in {"softmax", "softmax_logits", "softmax_probabilities"}:
                if activation == "softmax_probabilities":
                    probabilities = base.to(torch.float64)
                    row_sums = probabilities.sum(dim=1)
                    validation_checks.append(
                        (
                            "softmax probabilities must be nonnegative and sum to one",
                            (probabilities >= 0).all()
                            & torch.isclose(
                                row_sums,
                                torch.ones_like(row_sums),
                                rtol=1e-5,
                                atol=1e-6,
                            ).all(),
                        )
                    )
                else:
                    probabilities = torch.softmax(base.float(), dim=1).to(torch.float64)
                normalized_entropy = -(
                    probabilities
                    * probabilities.clamp_min(torch.finfo(torch.float64).tiny).log()
                ).sum(dim=1) / math.log(self.num_experts)
                softmax_scalars = [
                    probabilities.max(dim=1).values.sum(),
                    probabilities.gather(1, actual_gpu).sum(),
                    normalized_entropy.sum(),
                ]

            histogram_values = {
                "score": base.flatten(),
                "margin": margins,
                "gain_sum": gain_sums,
            }
            histogram_records = []
            for name, values in histogram_values.items():
                spec = self.histogram_contract[name]
                minimum = float(spec["minimum"])
                maximum = float(spec["maximum"])
                bins = int(spec["bins"])
                if not minimum < maximum or bins <= 0:
                    raise ValueError(f"invalid {name} histogram contract")
                histogram = table["histograms"].setdefault(
                    name,
                    {
                        "minimum": minimum,
                        "maximum": maximum,
                        "bins": bins,
                        "counts": torch.zeros(bins, dtype=torch.int64),
                        "underflow": 0,
                        "overflow": 0,
                    },
                )
                if (
                    histogram["minimum"], histogram["maximum"], histogram["bins"]
                ) != (minimum, maximum, bins):
                    raise ValueError(f"{name} histogram contract changed")
                histogram_records.append(
                    (
                        histogram,
                        _deterministic_histogram_counts(
                            values,
                            bins=bins,
                            minimum=minimum,
                            maximum=maximum,
                        ),
                        (values < minimum).sum(),
                        (values > maximum).sum(),
                    )
                )

            validation_values = torch.stack(
                [value.to(torch.bool) for _, value in validation_checks]
            ).to("cpu")
            for (message, _), valid in zip(
                validation_checks, validation_values.tolist(), strict=True
            ):
                if not valid:
                    raise ValueError(message)
            moment_rows = torch.stack(
                (
                    base.sum(dim=0, dtype=torch.float64),
                    base.square().sum(dim=0, dtype=torch.float64),
                    selection.sum(dim=0, dtype=torch.float64),
                    selection.square().sum(dim=0, dtype=torch.float64),
                )
            ).to("cpu")
            for field, values in zip(
                (
                    "score_sum_per_expert",
                    "score_sq_sum_per_expert",
                    "selection_score_sum_per_expert",
                    "selection_score_sq_sum_per_expert",
                ),
                moment_rows,
                strict=True,
            ):
                table[field] += values
            scalar_values = torch.stack(float_scalars + softmax_scalars).to(
                "cpu", torch.float64
            ).tolist()
            for field, value in zip(
                (
                    "token_score_std_sum",
                    "margin_sum",
                    "margin_sq_sum",
                    "gain_sum",
                    "gain_sq_sum",
                    "selected_gain_entropy_sum",
                    "softmax_max_sum",
                    "softmax_selected_mass_sum",
                    "softmax_normalized_entropy_sum",
                ),
                scalar_values,
                strict=True,
            ):
                table[field] += float(value)
            integer_values = torch.stack(
                [
                    low_count,
                    high_count,
                    changed,
                    *[
                        value
                        for _, _, underflow, overflow in histogram_records
                        for value in (underflow, overflow)
                    ],
                ]
            ).to("cpu", torch.int64).tolist()
            table["score_count"] += token_count
            table["margin_token_count"] += token_count
            table["gain_token_count"] += token_count
            table["selected_gain_entropy_count"] += token_count
            table["activation_value_count"] += (
                int(base.numel())
                if activation in {"sigmoid", "sigmoid_probabilities", "cosine"}
                else token_count
                if activation in {"softmax", "softmax_logits", "softmax_probabilities"}
                else 0
            )
            table["activation_low_count"] += int(integer_values[0])
            table["activation_high_count"] += int(integer_values[1])
            table["unbiased_shadow_counts"] += torch.bincount(
                shadow.flatten(), minlength=self.num_experts
            ).to("cpu", torch.int64)
            table["override_changed_slots"] += int(integer_values[2])
            table["override_slot_denominator"] += token_count * top_k
            for index, (histogram, counts, _, _) in enumerate(histogram_records):
                histogram["counts"] += counts.to("cpu", torch.int64)
                histogram["underflow"] += int(integer_values[3 + 2 * index])
                histogram["overflow"] += int(integer_values[4 + 2 * index])

        if router_inputs is not None:
            inputs = torch.as_tensor(router_inputs).detach()
            if inputs.ndim != 2 or inputs.shape[0] != token_count:
                raise ValueError("router inputs must align with routed tokens")
            sums = _sum_unit_router_inputs_by_expert(
                inputs,
                torch.as_tensor(
                    expert_indices, device=inputs.device, dtype=torch.int64
                ),
                num_experts=self.num_experts,
            )
            if not hasattr(self, "_centroid_sums"):
                self._centroid_sums: dict[int, torch.Tensor] = {}
            existing = self._centroid_sums.get(layer)
            cpu_sums = sums.to("cpu", torch.float64)
            if existing is None:
                self._centroid_sums[layer] = cpu_sums
            elif existing.shape != cpu_sums.shape:
                raise ValueError("router input dimension changed within one layer")
            else:
                existing.add_(cpu_sums)
            if pattern_sample_rows is not None and layer in self._pattern_routes:
                sampled_inputs = inputs.index_select(
                    0, pattern_sample_rows.to(inputs.device)
                ).to("cpu", torch.float32)
                if layer in self._pattern_router_inputs:
                    self._pattern_router_inputs[layer] = torch.cat(
                        (self._pattern_router_inputs[layer], sampled_inputs), dim=0
                    )
                else:
                    self._pattern_router_inputs[layer] = sampled_inputs

        categories = (
            categories
            if categories is None or isinstance(categories, _EncodedGroupLabels)
            else tuple(categories)
        )
        document_ids = (
            document_ids
            if document_ids is None or isinstance(document_ids, _EncodedGroupLabels)
            else tuple(document_ids)
        )
        encoded_sequence_ids = (
            global_sequence_ids
            if isinstance(global_sequence_ids, _EncodedGroupLabels)
            else _encode_group_labels(int(value) for value in global_sequence_ids)
            if global_sequence_ids is not None
            else None
        )
        encoded_lexical_ids = (
            token_ids
            if isinstance(token_ids, _EncodedGroupLabels)
            else _encode_group_labels(int(value) for value in token_ids)
            if token_ids is not None
            else None
        )
        if self._population_store is not None:
            self._enqueue_population_observation(
                {
                    "layer": layer,
                    "indices": indices,
                    "categories": categories,
                    "document_ids": document_ids,
                    "global_sequence_ids": encoded_sequence_ids,
                    "token_ids": encoded_lexical_ids,
                }
            )

        if categories is not None:
            labels = (
                categories
                if isinstance(categories, _EncodedGroupLabels)
                else list(categories)
            )
            if len(labels) != token_count:
                raise ValueError("category provenance length does not match routed tokens")
            self._group_add(self._category_counts, layer, labels, indices)
        if document_ids is not None:
            labels = (
                document_ids
                if isinstance(document_ids, _EncodedGroupLabels)
                else list(document_ids)
            )
            if len(labels) != token_count:
                raise ValueError("document provenance length does not match routed tokens")
            if self._population_store is None:
                self._group_add(self._document_counts, layer, labels, indices)
            if categories is not None:
                category_labels = (
                    categories.values
                    if isinstance(categories, _EncodedGroupLabels)
                    else list(categories)
                )
                if self._population_store is None:
                    document_categories = self._document_categories.setdefault(layer, {})
                    for document_id, category in zip(labels, category_labels, strict=True):
                        document_id = str(document_id)
                        category = str(category)
                        previous = document_categories.setdefault(document_id, category)
                        if previous != category:
                            raise ValueError("one D003 document maps to multiple categories")
        if global_sequence_ids is not None:
            assert encoded_sequence_ids is not None
            sequence_ids = encoded_sequence_ids
            if len(sequence_ids) != token_count:
                raise ValueError("global sequence provenance length does not match routed tokens")
            if self._population_store is None:
                sequence_keys, grouped_counts, grouped_tokens = _grouped_expert_counts(
                    sequence_ids, indices, num_experts=self.num_experts
                )
                count_table = self._sequence_counts.setdefault(layer, {})
                token_table = self._sequence_token_counts.setdefault(layer, {})
                for sequence_id, counts, tokens in zip(
                    sequence_keys, grouped_counts, grouped_tokens, strict=True
                ):
                    sequence_id = int(sequence_id)
                    count_table.setdefault(
                        sequence_id, torch.zeros(self.num_experts, dtype=torch.int64)
                    ).add_(counts)
                    token_table[sequence_id] = token_table.get(sequence_id, 0) + int(tokens)

        if token_ids is not None:
            assert encoded_lexical_ids is not None
            lexical_ids = encoded_lexical_ids
            if len(lexical_ids) != token_count:
                raise ValueError("lexical token identities do not match routed tokens")
            if self._population_store is None:
                labels = list(map(str, lexical_ids.values))
                table = self._control_counts.setdefault(
                    "lexical_token_identity_exact", {}
                )
                self._group_add(table, layer, labels, indices)

        if control_labels is not None:
            for control_name, raw_labels in control_labels.items():
                labels = (
                    raw_labels
                    if isinstance(raw_labels, _EncodedGroupLabels)
                    else list(raw_labels)
                )
                if len(labels) != token_count:
                    raise ValueError(f"{control_name} control provenance length is invalid")
                self._group_add(
                    self._control_counts.setdefault(str(control_name), {}),
                    layer,
                    labels,
                    indices,
                )

        if global_sequence_ids is None:
            layer_windows = self._window_counts.setdefault(layer, {})
            layer_pending = self._window_pending.setdefault(layer, {})
            for window_size in self.window_tokens:
                pending = layer_pending.setdefault(window_size, [])
                pending.extend(row.clone() for row in indices)
                output = layer_windows.setdefault(window_size, [])
                while len(pending) >= window_size:
                    window = torch.stack(pending[:window_size])
                    del pending[:window_size]
                    output.append(torch.bincount(window.flatten(), minlength=self.num_experts))

    @staticmethod
    def _nested_lists(source: dict[int, dict[str, torch.Tensor]]) -> dict[str, dict[str, list[int]]]:
        return {
            str(layer): {key: value.tolist() for key, value in sorted(table.items())}
            for layer, table in sorted(source.items())
        }

    def finalize(self) -> dict[str, Any]:
        if self._population_store is not None:
            self._finish_population_writes()
            self._population_store.commit()
        for layer, counts in self._expert_counts.items():
            if int(counts.sum()) != self._routed_tokens[layer] * self._top_k[layer]:
                raise ValueError(f"assignment conservation failed for layer {layer}")
        return {
            "schema_version": 1,
            "population_store": (
                {
                    "backend": "sqlite3",
                    "path": str(self._population_store_path),
                }
                if self._population_store_path is not None
                else None
            ),
            "expert_counts_per_layer": {
                str(layer): counts.tolist() for layer, counts in sorted(self._expert_counts.items())
            },
            "gain_sum_per_layer_expert": {
                str(layer): gains.tolist() for layer, gains in sorted(self._gain_sums.items())
            },
            "topk_pair_counts_per_layer": {
                str(layer): counts.tolist() for layer, counts in sorted(self._pair_counts.items())
            },
            "route_signature_sample": self._finalize_route_signature_sample(),
            "reconstruction_sample_per_layer": {
                str(layer): {
                    "router_inputs": inputs.tolist(),
                    "actual_indices": self._pattern_routes[layer].tolist(),
                    "token_count": len(self._pattern_identities or ()),
                    "sample_identities": list(self._pattern_identities or ()),
                }
                for layer, inputs in sorted(self._pattern_router_inputs.items())
            },
            "layer_pair_agreement_sufficient_statistics": {
                key: dict(value)
                for key, value in sorted(self._layer_pair_agreement.items())
            },
            "routed_tokens_per_layer": {
                str(layer): value for layer, value in sorted(self._routed_tokens.items())
            },
            "top_k_per_layer": {
                str(layer): value for layer, value in sorted(self._top_k.items())
            },
            "load_metrics_per_layer": {
                str(layer): finalize_expert_load(counts)
                for layer, counts in sorted(self._expert_counts.items())
            },
            "routing_sufficient_statistics_per_layer": {
                str(layer): {
                    key: (value.tolist() if isinstance(value, torch.Tensor) else value)
                    for key, value in table.items()
                    if key != "histograms"
                } | {
                    "histograms": {
                        name: {
                            field: (value.tolist() if isinstance(value, torch.Tensor) else value)
                            for field, value in histogram.items()
                        }
                        for name, histogram in table["histograms"].items()
                    }
                }
                for layer, table in sorted(self._routing_raw.items())
            },
            "centroid_sufficient_statistics_per_layer": {
                str(layer): {
                    "unit_hidden_sum_per_expert": sums.tolist(),
                    "assignment_counts": self._expert_counts[layer].tolist(),
                }
                for layer, sums in sorted(getattr(self, "_centroid_sums", {}).items())
            },
            "category_counts_per_layer": self._nested_lists(self._category_counts),
            "document_counts_per_layer": self._nested_lists(self._document_counts),
            "document_categories_per_layer": {
                str(layer): dict(sorted(table.items()))
                for layer, table in sorted(self._document_categories.items())
            },
            "control_counts_per_layer": {
                str(layer): {
                    control: {
                        label: counts.tolist() for label, counts in sorted(layer_table.items())
                    }
                    for control, owner in sorted(self._control_counts.items())
                    if (layer_table := owner.get(layer)) is not None
                }
                for layer in sorted(self._expert_counts)
            },
            "sequence_counts_per_layer": {
                str(layer): {
                    str(sequence_id): counts.tolist()
                    for sequence_id, counts in sorted(table.items())
                }
                for layer, table in sorted(self._sequence_counts.items())
            },
            "sequence_token_counts_per_layer": {
                str(layer): {
                    str(sequence_id): token_count
                    for sequence_id, token_count in sorted(table.items())
                }
                for layer, table in sorted(self._sequence_token_counts.items())
            },
            "window_counts_per_layer": {
                str(layer): {
                    str(size): [counts.tolist() for counts in windows]
                    for size, windows in sorted(table.items())
                }
                for layer, table in sorted(self._window_counts.items())
            },
            "final_window_policy": "drop_incomplete",
        }

    def _finalize_route_signature_sample(self) -> dict[str, Any]:
        if self._pattern_identities is None or not self._pattern_routes:
            return {
                "sample_tokens": 0,
                "layer_order": [],
                "sample_identities": [],
                "route_counts": {},
            }
        layer_order = sorted(self._pattern_routes)
        route_counts: dict[str, int] = {}
        for token_index in range(len(self._pattern_identities)):
            signature = [
                self._pattern_routes[layer][token_index].sort().values.tolist()
                for layer in layer_order
            ]
            route_identity = json.dumps(signature, separators=(",", ":"))
            route_counts[route_identity] = route_counts.get(route_identity, 0) + 1
        return {
            "sample_tokens": len(self._pattern_identities),
            "layer_order": layer_order,
            "sample_identities": list(self._pattern_identities),
            "route_counts": dict(sorted(route_counts.items())),
        }


def _canonical_global_probe_identity_key(identity: str) -> tuple[int, int, int]:
    parts = str(identity).split(":")
    if len(parts) != 3:
        raise ValueError(
            "canonical global probe identity must be sequence:position:token"
        )
    try:
        key = tuple(int(value) for value in parts)
    except ValueError as error:
        raise ValueError(
            "canonical global probe identity must contain three integers"
        ) from error
    if any(value < 0 for value in key):
        raise ValueError("canonical global probe identity values must be nonnegative")
    return key


def _fixed_seed_shuffled_document_categories(
    document_categories: Mapping[str, str],
) -> tuple[list[str], list[str]]:
    documents = sorted(map(str, document_categories))
    shuffled_categories = [str(document_categories[document]) for document in documents]
    random.Random(20260814).shuffle(shuffled_categories)
    return documents, shuffled_categories


def _initialize_window_store(path: Path) -> None:
    with sqlite3.connect(path) as connection:
        connection.executescript(
            """
            CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            INSERT INTO metadata VALUES ('schema_version', '1');
            CREATE TABLE windows (
                layer INTEGER NOT NULL,
                window_tokens INTEGER NOT NULL,
                window_index INTEGER NOT NULL,
                counts_json TEXT NOT NULL,
                mard REAL NOT NULL,
                cv REAL NOT NULL,
                maxvio REAL NOT NULL,
                hottest_expert INTEGER NOT NULL,
                excess REAL NOT NULL,
                assignment_weight INTEGER NOT NULL,
                PRIMARY KEY (layer, window_tokens, window_index)
            );
            CREATE TABLE window_expert_deviation (
                layer INTEGER NOT NULL,
                window_tokens INTEGER NOT NULL,
                window_index INTEGER NOT NULL,
                expert INTEGER NOT NULL,
                relative_deviation REAL NOT NULL,
                PRIMARY KEY (layer, window_tokens, window_index, expert)
            );
            """
        )


def _stream_spilled_population_layer_worker(
    stores: list[dict[str, Any]],
    layer: str,
    expert_count: int,
    top_k: int,
    window_tokens: tuple[int, ...],
    bad_window_mard_thresholds: tuple[float, ...],
    lexical_min_token_count: int,
    window_artifact_path: str,
) -> dict[str, Any]:
    path = Path(window_artifact_path)
    _initialize_window_store(path)
    return _stream_spilled_population_layer(
        [{"population_store": store} for store in stores],
        layer=layer,
        expert_count=expert_count,
        top_k=top_k,
        window_tokens=window_tokens,
        bad_window_mard_thresholds=bad_window_mard_thresholds,
        lexical_min_token_count=lexical_min_token_count,
        window_artifact_path=path,
    )


def _consolidate_window_stores(
    output_path: Path,
    layer_paths: Iterable[tuple[str, Path]],
) -> None:
    _initialize_window_store(output_path)
    with sqlite3.connect(output_path) as connection:
        for index, (layer, path) in enumerate(layer_paths):
            alias = f"layer_{index}"
            connection.execute(f"ATTACH DATABASE ? AS {alias}", (str(path),))
            connection.execute(
                f"INSERT INTO windows SELECT * FROM {alias}.windows "
                "WHERE layer=? ORDER BY layer, window_tokens, window_index",
                (int(layer),),
            )
            connection.execute(
                f"INSERT INTO window_expert_deviation "
                f"SELECT * FROM {alias}.window_expert_deviation "
                "WHERE layer=? ORDER BY layer, window_tokens, window_index, expert",
                (int(layer),),
            )
            connection.commit()
            connection.execute(f"DETACH DATABASE {alias}")


def merge_rank_artifacts(
    rank_artifacts: Iterable[Mapping[str, Any]],
    *,
    window_tokens: Iterable[int],
    bad_window_mard_thresholds: Iterable[float],
    lexical_min_token_count: int = 1,
    window_artifact_path: str | Path | None = None,
) -> dict[str, Any]:
    """Merge rank-local additive statistics in canonical sequence order."""
    artifacts = list(rank_artifacts)
    windows = tuple(sorted({int(value) for value in window_tokens}))
    window_thresholds = tuple(float(value) for value in bad_window_mard_thresholds)
    if not artifacts or not windows or any(value <= 0 for value in windows):
        raise ValueError("rank artifacts and positive window sizes are required")
    window_path = None if window_artifact_path is None else Path(window_artifact_path)
    if window_path is not None:
        window_path.parent.mkdir(parents=True, exist_ok=True)
        if window_path.exists():
            raise FileExistsError(window_path)

    layers = sorted(
        {layer for artifact in artifacts for layer in artifact["expert_counts_per_layer"]},
        key=int,
    )
    population_store_flags = [
        artifact.get("population_store") is not None for artifact in artifacts
    ]
    if any(population_store_flags) and not all(population_store_flags):
        raise ValueError("population stores are missing on one or more ranks")
    spilled_by_layer: dict[str, dict[str, Any]] = {}
    if window_path is not None and all(population_store_flags):
        stores = [dict(artifact["population_store"]) for artifact in artifacts]
        temporary_directory = tempfile.TemporaryDirectory(
            prefix="anonymous-moe-window-layers-"
        )
        layer_paths = [
            (layer, Path(temporary_directory.name) / f"layer-{int(layer):04d}.sqlite3")
            for layer in layers
        ]
        workers = min(len(layer_paths), 16, max(1, os.cpu_count() or 1))
        executor = ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context("spawn"),
        )
        futures = {}
        try:
            try:
                for layer, layer_path in layer_paths:
                    local_counts = [
                        torch.as_tensor(
                            artifact["expert_counts_per_layer"][layer], dtype=torch.int64
                        )
                        for artifact in artifacts
                    ]
                    expert_count = int(local_counts[0].numel())
                    if any(counts.shape != (expert_count,) for counts in local_counts):
                        raise ValueError(f"expert count shape changed for layer {layer}")
                    top_k_values = {
                        int(artifact["top_k_per_layer"][layer]) for artifact in artifacts
                    }
                    if len(top_k_values) != 1:
                        raise ValueError(f"top_k changed across ranks for layer {layer}")
                    futures[layer] = executor.submit(
                        _stream_spilled_population_layer_worker,
                        stores,
                        layer,
                        expert_count,
                        top_k_values.pop(),
                        windows,
                        window_thresholds,
                        int(lexical_min_token_count),
                        str(layer_path),
                    )
                spilled_by_layer = {
                    layer: futures[layer].result() for layer in layers
                }
            finally:
                executor.shutdown(wait=True, cancel_futures=True)
            _consolidate_window_stores(window_path, layer_paths)
        finally:
            temporary_directory.cleanup()
    elif window_path is not None:
        _initialize_window_store(window_path)
    merged: dict[str, Any] = {
        "schema_version": 1,
        "expert_counts_per_layer": {},
        "gain_sum_per_layer_expert": {},
        "topk_pair_counts_per_layer": {},
        "topk_pair_frequency_per_layer": {},
        "topk_pair_metrics_per_layer": {},
        "execution_capacity_per_layer": {},
        "route_signature_sample": {},
        "layer_pair_agreement": {},
        "layer_agreement_summary": {},
        "routed_tokens_per_layer": {},
        "top_k_per_layer": {},
        "load_metrics_per_layer": {},
        "category_counts_per_layer": {},
        "category_metrics_per_layer": {},
        "document_counts_per_layer": {},
        "document_categories_per_layer": {},
        "sequence_counts_per_layer": {},
        "sequence_token_counts_per_layer": {},
        "window_counts_per_layer": {},
        "window_load_metrics_per_layer": {},
        "routing_sufficient_statistics_per_layer": {},
        "routing_metrics_per_layer": {},
        "centroid_sufficient_statistics_per_layer": {},
        "centroid_geometry_per_layer": {},
        "functional_alignment_per_layer": {},
        "centroid_reconstruction_override_per_layer": {},
        "control_counts_per_layer": {},
        "control_metrics_per_layer": {},
        "output_similarity_sufficient_statistics_per_layer": {},
        "output_similarity_metrics_per_layer": {},
        "final_window_policy": "drop_incomplete",
        "scope": "global_additive_sufficient_statistics",
    }

    def merge_named(layer: str, field: str, expert_count: int) -> dict[str, list[int]]:
        output: dict[str, torch.Tensor] = {}
        for artifact in artifacts:
            for key, values in artifact.get(field, {}).get(layer, {}).items():
                counts = torch.as_tensor(values, dtype=torch.int64)
                if counts.shape != (expert_count,):
                    raise ValueError(f"malformed {field} counts for layer {layer}")
                output.setdefault(key, torch.zeros(expert_count, dtype=torch.int64)).add_(counts)
        return {key: value.tolist() for key, value in sorted(output.items())}

    for layer in layers:
        local_counts = [
            torch.as_tensor(artifact["expert_counts_per_layer"][layer], dtype=torch.int64)
            for artifact in artifacts
            if layer in artifact["expert_counts_per_layer"]
        ]
        expert_count = int(local_counts[0].numel())
        if any(counts.shape != (expert_count,) for counts in local_counts):
            raise ValueError(f"expert count shape changed for layer {layer}")
        global_counts = torch.stack(local_counts).sum(dim=0)
        top_k_values = {
            int(artifact["top_k_per_layer"][layer])
            for artifact in artifacts
            if layer in artifact["top_k_per_layer"]
        }
        if len(top_k_values) != 1:
            raise ValueError(f"top_k changed across ranks for layer {layer}")
        top_k = top_k_values.pop()
        routed_tokens = sum(
            int(artifact["routed_tokens_per_layer"][layer])
            for artifact in artifacts
            if layer in artifact["routed_tokens_per_layer"]
        )
        if int(global_counts.sum()) != routed_tokens * top_k:
            raise ValueError(f"assignment conservation failed after rank merge for layer {layer}")
        spilled_population = None
        if all(population_store_flags):
            spilled_population = (
                spilled_by_layer[layer]
                if window_path is not None
                else _stream_spilled_population_layer(
                    artifacts,
                    layer=layer,
                    expert_count=expert_count,
                    top_k=top_k,
                    window_tokens=windows,
                    bad_window_mard_thresholds=window_thresholds,
                    lexical_min_token_count=lexical_min_token_count,
                    window_artifact_path=None,
                )
            )
        if spilled_population is not None:
            if spilled_population["routed_tokens"] != routed_tokens or not torch.equal(
                spilled_population["sequence_global_counts"], global_counts
            ):
                raise ValueError(f"spilled sequence totals differ from global counts for layer {layer}")
        gain_sums = torch.stack(
            [
                torch.as_tensor(artifact["gain_sum_per_layer_expert"][layer], dtype=torch.float64)
                for artifact in artifacts
                if layer in artifact["gain_sum_per_layer_expert"]
            ]
        ).sum(dim=0)

        sequence_counts: dict[int, torch.Tensor] = {}
        sequence_token_counts: dict[int, int] = {}
        if spilled_population is None:
            for artifact in artifacts:
                counts_table = artifact.get("sequence_counts_per_layer", {}).get(layer, {})
                token_table = artifact.get("sequence_token_counts_per_layer", {}).get(layer, {})
                if set(counts_table) != set(token_table):
                    raise ValueError(f"sequence provenance identities differ for layer {layer}")
                for raw_sequence_id, values in counts_table.items():
                    sequence_id = int(raw_sequence_id)
                    if sequence_id in sequence_counts:
                        raise ValueError(
                            f"global sequence {sequence_id} occurs on multiple ranks for layer {layer}"
                        )
                    counts = torch.as_tensor(values, dtype=torch.int64)
                    token_count = int(token_table[raw_sequence_id])
                    if counts.shape != (expert_count,) or int(counts.sum()) != token_count * top_k:
                        raise ValueError(f"sequence conservation failed for layer {layer}")
                    sequence_counts[sequence_id] = counts
                    sequence_token_counts[sequence_id] = token_count
            if sequence_counts and not torch.equal(
                torch.stack(list(sequence_counts.values())).sum(dim=0), global_counts
            ):
                raise ValueError(f"sequence totals differ from global counts for layer {layer}")

            window_table: dict[str, list[list[int]]] = {}
            ordered_sequences = sorted(sequence_counts)
            for window_size in windows:
                completed: list[list[int]] = []
                pending_counts = torch.zeros(expert_count, dtype=torch.int64)
                pending_tokens = 0
                for sequence_id in ordered_sequences:
                    sequence_tokens = sequence_token_counts[sequence_id]
                    if pending_tokens + sequence_tokens > window_size:
                        raise ValueError(
                            f"window {window_size} is not aligned to canonical sequences"
                        )
                    pending_counts += sequence_counts[sequence_id]
                    pending_tokens += sequence_tokens
                    if pending_tokens == window_size:
                        completed.append(pending_counts.tolist())
                        pending_counts.zero_()
                        pending_tokens = 0
                window_table[str(window_size)] = completed
        else:
            window_table = spilled_population["window_table"]

        merged["expert_counts_per_layer"][layer] = global_counts.tolist()
        merged["gain_sum_per_layer_expert"][layer] = gain_sums.tolist()
        pair_counts = torch.stack(
            [
                torch.as_tensor(
                    artifact["topk_pair_counts_per_layer"][layer], dtype=torch.int64
                )
                for artifact in artifacts
            ]
        ).sum(dim=0)
        if pair_counts.shape != (expert_count, expert_count):
            raise ValueError(f"Top-K pair counts are malformed for layer {layer}")
        merged["topk_pair_counts_per_layer"][layer] = pair_counts.tolist()
        merged["topk_pair_frequency_per_layer"][layer] = (
            pair_counts.to(torch.float64) / routed_tokens
        ).tolist()
        jaccard = torch.zeros_like(pair_counts, dtype=torch.float64)
        pmi: list[list[float | None]] = [
            [None for _ in range(expert_count)] for _ in range(expert_count)
        ]
        for left in range(expert_count):
            for right in range(expert_count):
                if left == right:
                    continue
                pair = int(pair_counts[min(left, right), max(left, right)].item())
                union = int(global_counts[left] + global_counts[right]) - pair
                if union > 0:
                    jaccard[left, right] = pair / union
                if pair > 0 and global_counts[left] > 0 and global_counts[right] > 0:
                    pmi[left][right] = math.log(
                        (pair * routed_tokens)
                        / (int(global_counts[left]) * int(global_counts[right]))
                    )
        merged["topk_pair_metrics_per_layer"][layer] = {
            "jaccard": jaccard.tolist(),
            "pmi": pmi,
            "pmi_zero_pair_policy": "null",
        }
        assignment_count = int(global_counts.sum().item())
        merged["execution_capacity_per_layer"][layer] = {
            "selected_assignments": assignment_count,
            "executed_assignments": assignment_count,
            "dropped_assignments": 0,
            "overflow_assignments": 0,
            "rerouted_assignments": 0,
            "selected_slots_per_expert": global_counts.tolist(),
            "executed_slots_per_expert": global_counts.tolist(),
            "dropped_slots_per_expert": [0] * expert_count,
            "overflow_slots_per_expert": [0] * expert_count,
            "drop_fraction": 0.0,
            "proof_status": "PROVEN_ZERO_NO_CAPACITY_OR_DROP_INTERFACE",
            "source_boundary": "authoritative_moe_general_routing_inputs_dispatch",
        }
        merged["routed_tokens_per_layer"][layer] = routed_tokens
        merged["top_k_per_layer"][layer] = top_k
        merged["load_metrics_per_layer"][layer] = finalize_expert_load(global_counts)
        routing_records = [
            artifact.get("routing_sufficient_statistics_per_layer", {}).get(layer)
            for artifact in artifacts
        ]
        present_routing_records = [record for record in routing_records if record is not None]
        if present_routing_records and len(present_routing_records) != len(artifacts):
            raise ValueError(f"full routing scores are missing on one or more ranks for layer {layer}")
        if present_routing_records:
            conventions = {record["score_convention"] for record in present_routing_records}
            if len(conventions) != 1:
                raise ValueError(f"score convention changed across ranks for layer {layer}")
            activations = {record["score_activation"] for record in present_routing_records}
            if len(activations) != 1:
                raise ValueError(f"score activation changed across ranks for layer {layer}")

            def sum_vector(field: str, dtype: torch.dtype) -> torch.Tensor:
                values = [torch.as_tensor(record[field], dtype=dtype) for record in present_routing_records]
                if any(value.shape != (expert_count,) for value in values):
                    raise ValueError(f"malformed routing {field} for layer {layer}")
                return torch.stack(values).sum(dim=0)

            def sum_scalar(field: str) -> float:
                return sum(float(record[field]) for record in present_routing_records)

            score_sum = sum_vector("score_sum_per_expert", torch.float64)
            score_sq_sum = sum_vector("score_sq_sum_per_expert", torch.float64)
            selection_score_sum = sum_vector(
                "selection_score_sum_per_expert", torch.float64
            )
            selection_score_sq_sum = sum_vector(
                "selection_score_sq_sum_per_expert", torch.float64
            )
            score_count = int(sum_scalar("score_count"))
            token_score_std_sum = sum_scalar("token_score_std_sum")
            shadow_counts = sum_vector("unbiased_shadow_counts", torch.int64)
            margin_sum = sum_scalar("margin_sum")
            margin_sq_sum = sum_scalar("margin_sq_sum")
            margin_count = int(sum_scalar("margin_token_count"))
            gain_sum = sum_scalar("gain_sum")
            gain_sq_sum = sum_scalar("gain_sq_sum")
            gain_count = int(sum_scalar("gain_token_count"))
            selected_gain_entropy_sum = sum_scalar("selected_gain_entropy_sum")
            selected_gain_entropy_count = int(sum_scalar("selected_gain_entropy_count"))
            changed_slots = int(sum_scalar("override_changed_slots"))
            slot_denominator = int(sum_scalar("override_slot_denominator"))
            if score_count <= 0 or margin_count <= 0 or gain_count <= 0 or slot_denominator <= 0:
                raise ValueError(f"routing denominators are empty for layer {layer}")
            merged_histograms: dict[str, Any] = {}
            for histogram_name in ("score", "margin", "gain_sum"):
                histograms = [record["histograms"][histogram_name] for record in present_routing_records]
                identities = {
                    (float(item["minimum"]), float(item["maximum"]), int(item["bins"]))
                    for item in histograms
                }
                if len(identities) != 1:
                    raise ValueError(f"{histogram_name} histogram identity changed across ranks")
                minimum, maximum, bins = identities.pop()
                histogram_counts = torch.stack(
                    [torch.as_tensor(item["counts"], dtype=torch.int64) for item in histograms]
                ).sum(dim=0)
                underflow = sum(int(item["underflow"]) for item in histograms)
                overflow = sum(int(item["overflow"]) for item in histograms)
                merged_histograms[histogram_name] = {
                    "minimum": minimum,
                    "maximum": maximum,
                    "bins": bins,
                    "counts": histogram_counts.tolist(),
                    "underflow": underflow,
                    "overflow": overflow,
                    "quantiles": _quantiles_from_fixed_histogram(
                        counts=histogram_counts,
                        minimum=minimum,
                        maximum=maximum,
                        underflow=underflow,
                        overflow=overflow,
                    ),
                }
            score_mean = score_sum / score_count
            score_variance = (score_sq_sum / score_count - score_mean.square()).clamp_min(0)
            selection_score_mean = selection_score_sum / score_count
            selection_score_variance = (
                selection_score_sq_sum / score_count - selection_score_mean.square()
            ).clamp_min(0)
            margin_mean = margin_sum / margin_count
            gain_mean = gain_sum / gain_count
            actual_load = merged["load_metrics_per_layer"][layer]
            shadow_load = finalize_expert_load(shadow_counts)
            merged["routing_sufficient_statistics_per_layer"][layer] = {
                "score_convention": conventions.pop(),
                "score_activation": next(iter(activations)),
                "score_sum_per_expert": score_sum.tolist(),
                "score_sq_sum_per_expert": score_sq_sum.tolist(),
                "selection_score_sum_per_expert": selection_score_sum.tolist(),
                "selection_score_sq_sum_per_expert": selection_score_sq_sum.tolist(),
                "score_count": score_count,
                "token_score_std_sum": token_score_std_sum,
                "margin_sum": margin_sum,
                "margin_sq_sum": margin_sq_sum,
                "margin_token_count": margin_count,
                "gain_sum": gain_sum,
                "gain_sq_sum": gain_sq_sum,
                "gain_token_count": gain_count,
                "selected_gain_entropy_sum": selected_gain_entropy_sum,
                "selected_gain_entropy_count": selected_gain_entropy_count,
                "unbiased_shadow_counts": shadow_counts.tolist(),
                "override_changed_slots": changed_slots,
                "override_slot_denominator": slot_denominator,
                "histograms": merged_histograms,
            }
            merged["routing_metrics_per_layer"][layer] = {
                "score_mean_per_expert": score_mean.tolist(),
                "score_std_per_expert": score_variance.sqrt().tolist(),
                "selection_score_mean_per_expert": selection_score_mean.tolist(),
                "selection_score_std_per_expert": selection_score_variance.sqrt().tolist(),
                "mean_token_score_std": token_score_std_sum / score_count,
                "margin_mean": margin_mean,
                "margin_std": math.sqrt(max(0.0, margin_sq_sum / margin_count - margin_mean**2)),
                "margin_quantiles": merged_histograms["margin"]["quantiles"],
                "gain_sum_mean": gain_mean,
                "gain_sum_std": math.sqrt(max(0.0, gain_sq_sum / gain_count - gain_mean**2)),
                "gain_sum_quantiles": merged_histograms["gain_sum"]["quantiles"],
                "selected_gain_entropy_mean": (
                    selected_gain_entropy_sum / selected_gain_entropy_count
                ),
                "score_quantiles": merged_histograms["score"]["quantiles"],
                "override_rate": changed_slots / slot_denominator,
                "unbiased_shadow_load": {
                    "expert_counts": shadow_counts.tolist(),
                    **shadow_load,
                },
                "internalization_gap": {
                    "mard_difference": float(actual_load["mard"]) - float(shadow_load["mard"]),
                    "cv_difference": float(actual_load["cv"]) - float(shadow_load["cv"]),
                    "maxvio_difference": float(actual_load["maxvio"]) - float(shadow_load["maxvio"]),
                    "override_rate": changed_slots / slot_denominator,
                },
            }
            activation = next(iter(activations))
            activation_count = int(sum_scalar("activation_value_count"))
            if activation in {"sigmoid", "sigmoid_probabilities", "cosine"}:
                if activation_count <= 0:
                    raise ValueError("activation saturation denominator is empty")
                low = sum_scalar("activation_low_count") / activation_count
                high = sum_scalar("activation_high_count") / activation_count
                merged["routing_metrics_per_layer"][layer][
                    ("sigmoid_saturation" if activation == "sigmoid_probabilities" else f"{activation}_saturation")
                ] = {
                    (
                        "below_0.01_fraction"
                        if activation in {"sigmoid", "sigmoid_probabilities"}
                        else "below_negative_0.99_fraction"
                    ): low,
                    "above_0.99_fraction": high,
                }
            elif activation in {"softmax", "softmax_logits", "softmax_probabilities"}:
                if activation_count <= 0:
                    raise ValueError("softmax concentration denominator is empty")
                merged["routing_metrics_per_layer"][layer]["softmax_concentration"] = {
                    "temperature": 1.0,
                    "maximum_probability_mean": sum_scalar("softmax_max_sum") / activation_count,
                    "selected_topk_probability_mass_mean": sum_scalar(
                        "softmax_selected_mass_sum"
                    ) / activation_count,
                    "normalized_entropy_mean": sum_scalar(
                        "softmax_normalized_entropy_sum"
                    ) / activation_count,
                }
        centroid_records = [
            artifact.get("centroid_sufficient_statistics_per_layer", {}).get(layer)
            for artifact in artifacts
        ]
        present_centroids = [record for record in centroid_records if record is not None]
        if present_centroids and len(present_centroids) != len(artifacts):
            raise ValueError(f"centroid sufficient statistics are missing on a rank for layer {layer}")
        if present_centroids:
            hidden_sums = torch.stack(
                [
                    torch.as_tensor(record["unit_hidden_sum_per_expert"], dtype=torch.float64)
                    for record in present_centroids
                ]
            ).sum(dim=0)
            assignment_counts = torch.stack(
                [
                    torch.as_tensor(record["assignment_counts"], dtype=torch.int64)
                    for record in present_centroids
                ]
            ).sum(dim=0)
            if hidden_sums.shape[0] != expert_count or not torch.equal(
                assignment_counts, global_counts
            ):
                raise ValueError(f"centroid assignments differ from actual load for layer {layer}")
            active = assignment_counts > 0
            centroids = torch.zeros_like(hidden_sums)
            centroids[active] = torch.nn.functional.normalize(hidden_sums[active], dim=1)
            compactness = torch.full((expert_count,), torch.nan, dtype=torch.float64)
            compactness[active] = torch.linalg.vector_norm(hidden_sums[active], dim=1) / assignment_counts[
                active
            ].to(torch.float64)
            active_centroids = centroids[active]
            cosine_matrix = active_centroids @ active_centroids.T
            if len(active_centroids) > 1:
                pair_mask = torch.triu(
                    torch.ones_like(cosine_matrix, dtype=torch.bool), diagonal=1
                )
                between = 1.0 - cosine_matrix[pair_mask]
                between_mean = float(between.mean().item())
            else:
                between = torch.empty(0, dtype=torch.float64)
                between_mean = None
            token_compactness = float(
                torch.linalg.vector_norm(hidden_sums[active], dim=1).sum().item()
                / assignment_counts.sum().item()
            )
            within_mean = 1.0 - token_compactness
            merged["centroid_sufficient_statistics_per_layer"][layer] = {
                "unit_hidden_sum_per_expert": hidden_sums.tolist(),
                "assignment_counts": assignment_counts.tolist(),
            }
            merged["centroid_geometry_per_layer"][layer] = {
                "centroid_source": "reconstructed_actual_router_input",
                "centroids": centroids.tolist(),
                "compactness_per_expert": [
                    None if not bool(active[index]) else float(compactness[index].item())
                    for index in range(expert_count)
                ],
                "compactness_token_weighted_mean": token_compactness,
                "compactness_active_expert_equal_mean": float(compactness[active].mean().item()),
                "compactness_minimum": float(compactness[active].min().item()),
                "pairwise_cosine_matrix_active_experts": cosine_matrix.tolist(),
                "between_distance_mean": between_mean,
                "between_distance_min": float(between.min().item()) if between.numel() else None,
                "between_distance_max": float(between.max().item()) if between.numel() else None,
                "within_distance_token_weighted_mean": within_mean,
                "within_to_between_ratio": (
                    within_mean / between_mean
                    if between_mean is not None and between_mean > 0
                    else None
                ),
            }
        merged_category_counts = merge_named(
            layer, "category_counts_per_layer", expert_count
        )
        merged["category_counts_per_layer"][layer] = merged_category_counts
        token_balanced_category_metrics = finalize_category_routing(
            merged_category_counts
        )
        if spilled_population is None:
            merged["document_counts_per_layer"][layer] = merge_named(
                layer, "document_counts_per_layer", expert_count
            )
            document_categories: dict[str, str] = {}
            for artifact in artifacts:
                for document_id, category in artifact.get(
                    "document_categories_per_layer", {}
                ).get(layer, {}).items():
                    previous = document_categories.setdefault(document_id, category)
                    if previous != category:
                        raise ValueError("one D003 document maps to multiple categories across ranks")
            merged["document_categories_per_layer"][layer] = dict(
                sorted(document_categories.items())
            )
            document_balanced_joint: dict[str, torch.Tensor] = {}
            for document_id, counts in merged["document_counts_per_layer"][layer].items():
                if document_id not in document_categories:
                    raise ValueError("document category is missing after rank merge")
                values = torch.as_tensor(counts, dtype=torch.float64)
                document_balanced_joint.setdefault(
                    document_categories[document_id],
                    torch.zeros(expert_count, dtype=torch.float64),
                ).add_(values / values.sum())
        else:
            merged["document_counts_per_layer"][layer] = {}
            merged["document_categories_per_layer"][layer] = {}
            document_categories = {}
            document_balanced_joint = spilled_population["document_balanced_joint"]
        merged["category_metrics_per_layer"][layer] = {
            "token_balanced": token_balanced_category_metrics,
            "document_balanced": finalize_category_routing(document_balanced_joint),
        }
        if spilled_population is None:
            documents, shuffled_categories = _fixed_seed_shuffled_document_categories(
                document_categories
            )
            shuffled_joint: dict[str, torch.Tensor] = {}
            shuffled_document_joint: dict[str, torch.Tensor] = {}
            for document_id, shuffled_category in zip(
                documents, shuffled_categories, strict=True
            ):
                document_values = torch.as_tensor(
                    merged["document_counts_per_layer"][layer][document_id],
                    dtype=torch.float64,
                )
                shuffled_joint.setdefault(
                    shuffled_category, torch.zeros(expert_count, dtype=torch.float64)
                ).add_(document_values)
                shuffled_document_joint.setdefault(
                    shuffled_category, torch.zeros(expert_count, dtype=torch.float64)
                ).add_(document_values / document_values.sum())
        else:
            shuffled_joint = spilled_population["shuffled_token_joint"]
            shuffled_document_joint = spilled_population["shuffled_document_joint"]
        merged["category_metrics_per_layer"][layer][
            "shuffled_token_balanced_seed_20260814"
        ] = finalize_category_routing(shuffled_joint)
        merged["category_metrics_per_layer"][layer][
            "shuffled_document_balanced_seed_20260814"
        ] = finalize_category_routing(shuffled_document_joint)

        control_names = sorted(
            {
                control
                for artifact in artifacts
                for control in artifact.get("control_counts_per_layer", {})
                .get(layer, {})
            }
        )
        merged["control_counts_per_layer"][layer] = {}
        merged["control_metrics_per_layer"][layer] = {}
        for control in control_names:
            joint: dict[str, torch.Tensor] = {}
            for artifact in artifacts:
                for label, values in (
                    artifact.get("control_counts_per_layer", {})
                    .get(layer, {})
                    .get(control, {})
                    .items()
                ):
                    counts = torch.as_tensor(values, dtype=torch.int64)
                    if counts.shape != (expert_count,):
                        raise ValueError(f"malformed {control} control counts for layer {layer}")
                    joint.setdefault(
                        label, torch.zeros(expert_count, dtype=torch.int64)
                    ).add_(counts)
            if not torch.equal(torch.stack(list(joint.values())).sum(dim=0), global_counts):
                raise ValueError(f"{control} control counts do not conserve assignments")
            merged["control_counts_per_layer"][layer][control] = {
                label: counts.tolist() for label, counts in sorted(joint.items())
            }
            merged["control_metrics_per_layer"][layer][control] = finalize_category_routing(
                joint
            )
        if spilled_population is not None:
            merged["control_metrics_per_layer"][layer][
                "lexical_token_identity_exact"
            ] = spilled_population["lexical_token_identity_exact"]
        merged["sequence_counts_per_layer"][layer] = {
            str(key): value.tolist() for key, value in sorted(sequence_counts.items())
        }
        merged["sequence_token_counts_per_layer"][layer] = {
            str(key): value for key, value in sorted(sequence_token_counts.items())
        }
        merged["window_counts_per_layer"][layer] = window_table
        merged["window_load_metrics_per_layer"][layer] = (
            spilled_population["window_summaries"]
            if spilled_population is not None and window_path is not None
            else {
                size: _window_load_summary(
                    global_counts=global_counts,
                    window_counts=[torch.as_tensor(value) for value in values],
                    bad_window_mard_thresholds=window_thresholds,
                )
                for size, values in window_table.items()
            }
        )
        output_records = [
            artifact.get("output_similarity_sufficient_statistics_per_layer", {}).get(layer)
            for artifact in artifacts
        ]
        present_outputs = [record for record in output_records if record is not None]
        if present_outputs:
            selection_rules = {record["selection_rule"] for record in present_outputs}
            sample_seeds = {int(record["sample_seed"]) for record in present_outputs}
            if len(selection_rules) != 1 or len(sample_seeds) != 1:
                raise ValueError(f"output-similarity sample contract changed for layer {layer}")
            sample_identities: list[str] = []
            for record in present_outputs:
                identities = list(record["sample_identities"])
                if identities != list(record["sample_identities"]):
                    raise ValueError(f"output-similarity sample identity sequence is invalid for layer {layer}")
                sample_identities.extend(identities)
            sample_identities.sort(key=_canonical_global_probe_identity_key)
            cosine_sum = torch.stack(
                [torch.as_tensor(record["cosine_sum_matrix"], dtype=torch.float64) for record in present_outputs]
            ).sum(dim=0)
            sample_count = sum(int(record["sample_token_count"]) for record in present_outputs)
            pes_numerator = sum(float(record["pes_numerator"]) for record in present_outputs)
            pes_denominator = sum(int(record["pes_denominator"]) for record in present_outputs)
            norm_sum = torch.stack(
                [torch.as_tensor(record["output_norm_sum_per_expert"], dtype=torch.float64) for record in present_outputs]
            ).sum(dim=0)
            norm_sq_sum = torch.stack(
                [torch.as_tensor(record["output_norm_sq_sum_per_expert"], dtype=torch.float64) for record in present_outputs]
            ).sum(dim=0)
            output_feature_sum = torch.stack(
                [
                    torch.as_tensor(
                        record["output_feature_sum_per_expert"], dtype=torch.float64
                    )
                    for record in present_outputs
                ]
            ).sum(dim=0)
            output_feature_sq_sum = torch.stack(
                [
                    torch.as_tensor(
                        record["output_feature_sq_sum_per_expert"], dtype=torch.float64
                    )
                    for record in present_outputs
                ]
            ).sum(dim=0)
            if cosine_sum.shape != (expert_count, expert_count) or sample_count <= 0:
                raise ValueError(f"output similarity matrix is malformed for layer {layer}")
            norm_mean = norm_sum / sample_count
            norm_std = (norm_sq_sum / sample_count - norm_mean.square()).clamp_min(0).sqrt()
            output_feature_variance = (
                output_feature_sq_sum / sample_count
                - (output_feature_sum / sample_count).square()
            ).clamp_min(0)
            cosine_matrix = cosine_sum / sample_count
            output_matrix_rank = finalize_router_matrix(cosine_matrix)
            level2_records = [
                record
                for artifact in artifacts
                if (
                    record := artifact.get(
                        "output_similarity_level2_global_per_layer", {}
                    ).get(layer)
                )
                is not None
            ]
            if len(level2_records) != 1:
                raise ValueError(
                    f"Level-2 output metrics require exactly one global owner for layer {layer}"
                )
            level2 = level2_records[0]
            if (
                int(level2["sample_token_count"]) != sample_count
                or list(level2["sample_identities"]) != sample_identities
            ):
                raise ValueError(f"Level-2 output sample differs for layer {layer}")
            merged["output_similarity_sufficient_statistics_per_layer"][layer] = {
                "sample_token_count": sample_count,
                "cosine_sum_matrix": cosine_sum.tolist(),
                "pes_numerator": pes_numerator,
                "pes_denominator": pes_denominator,
                "output_norm_sum_per_expert": norm_sum.tolist(),
                "output_norm_sq_sum_per_expert": norm_sq_sum.tolist(),
                "output_feature_sum_per_expert": output_feature_sum.tolist(),
                "output_feature_sq_sum_per_expert": output_feature_sq_sum.tolist(),
                "selection_rule": present_outputs[0]["selection_rule"],
                "sample_seed": present_outputs[0]["sample_seed"],
                "sample_identities": sample_identities,
            }
            merged["output_similarity_metrics_per_layer"][layer] = {
                "cosine_matrix": cosine_matrix.tolist(),
                "pes_mean": pes_numerator / pes_denominator,
                "sample_token_count": sample_count,
                "output_norm_mean_per_expert": norm_mean.tolist(),
                "output_norm_std_per_expert": norm_std.tolist(),
                "output_feature_variance_mean_per_expert": output_feature_variance.mean(
                    dim=1
                ).tolist(),
                "output_similarity_matrix_rank": {
                    key: output_matrix_rank[key]
                    for key in (
                        "numerical_rank",
                        "effective_rank",
                        "stable_rank",
                        "singular_values",
                    )
                },
                **level2,
            }

    merged["dispatch_calls"] = sum(int(item.get("dispatch_calls", 0)) for item in artifacts)
    merged["world_size"] = len(artifacts)
    prediction_records = [artifact.get("prediction_sufficient_statistics") for artifact in artifacts]
    present_predictions = [record for record in prediction_records if record is not None]
    if present_predictions and len(present_predictions) != len(artifacts):
        raise ValueError("prediction sufficient statistics are missing on one or more ranks")
    if present_predictions:
        prediction_sample_identities: list[str] = []
        for record in present_predictions:
            identities = list(record["sample_identities"])
            if identities != list(record["sample_identities"]):
                raise ValueError("prediction sample identity sequence is invalid")
            prediction_sample_identities.extend(identities)
        prediction_sample_identities.sort(key=_canonical_global_probe_identity_key)
        token_histograms = [record["token_nll_histogram"] for record in present_predictions]
        sequence_histograms = [record["sequence_nll_histogram"] for record in present_predictions]
        token_edges = token_histograms[0]["edges"]
        sequence_edges = sequence_histograms[0]["edges"]
        ece_edges = present_predictions[0]["ece_edges"]
        if any(hist["edges"] != token_edges for hist in token_histograms):
            raise ValueError("token NLL histogram edges changed across ranks")
        if any(hist["edges"] != sequence_edges for hist in sequence_histograms):
            raise ValueError("sequence NLL histogram edges changed across ranks")
        if any(record["ece_edges"] != ece_edges for record in present_predictions):
            raise ValueError("ECE edges changed across ranks")

        def summed_list(field: str) -> torch.Tensor:
            values = [torch.as_tensor(record[field], dtype=torch.float64) for record in present_predictions]
            return torch.stack(values).sum(dim=0)

        token_counts = torch.stack(
            [torch.as_tensor(hist["counts"], dtype=torch.int64) for hist in token_histograms]
        ).sum(dim=0)
        sequence_counts = torch.stack(
            [torch.as_tensor(hist["counts"], dtype=torch.int64) for hist in sequence_histograms]
        ).sum(dim=0)
        target_count = sum(int(record["target_count"]) for record in present_predictions)
        sequence_count = sum(int(record["sequence_count"]) for record in present_predictions)
        if target_count <= 0 or sequence_count <= 0:
            raise ValueError("prediction denominators are empty")

        ece_count = summed_list("ece_count")
        ece_confidence = summed_list("ece_confidence_sum")
        ece_correct = summed_list("ece_correct_count")
        nonempty = ece_count > 0
        ece = float(
            (
                (
                    ece_confidence[nonempty] / ece_count[nonempty]
                    - ece_correct[nonempty] / ece_count[nonempty]
                ).abs()
                * ece_count[nonempty]
            ).sum().item()
            / target_count
        )
        merged["prediction_sufficient_statistics"] = {
            "sample_identities": prediction_sample_identities,
            "target_count": target_count,
            "sequence_count": sequence_count,
            "sequence_nll_sum": sum(
                float(record["sequence_nll_sum"]) for record in present_predictions
            ),
            "sequence_nll_sq_sum": sum(
                float(record["sequence_nll_sq_sum"]) for record in present_predictions
            ),
            "token_nll_histogram": {
                "edges": token_edges,
                "counts": token_counts.tolist(),
                "overflow": sum(int(hist["overflow"]) for hist in token_histograms),
            },
            "sequence_nll_histogram": {
                "edges": sequence_edges,
                "counts": sequence_counts.tolist(),
                "overflow": sum(int(hist["overflow"]) for hist in sequence_histograms),
            },
            "ece_edges": ece_edges,
            "ece_count": ece_count.to(torch.int64).tolist(),
            "ece_confidence_sum": ece_confidence.tolist(),
            "ece_correct_count": ece_correct.to(torch.int64).tolist(),
        }
        sequence_nll_sum = float(
            merged["prediction_sufficient_statistics"]["sequence_nll_sum"]
        )
        sequence_nll_sq_sum = float(
            merged["prediction_sufficient_statistics"]["sequence_nll_sq_sum"]
        )
        sequence_nll_mean = sequence_nll_sum / sequence_count
        merged["prediction_metrics"] = {
            "top1_accuracy": sum(int(record["top1_correct"]) for record in present_predictions) / target_count,
            "top5_accuracy": sum(int(record["top5_correct"]) for record in present_predictions) / target_count,
            "top10_accuracy": sum(int(record["top10_correct"]) for record in present_predictions) / target_count,
            "entropy_mean": sum(float(record["entropy_sum"]) for record in present_predictions) / target_count,
            "true_token_probability_mean": sum(
                float(record["true_probability_sum"]) for record in present_predictions
            ) / target_count,
            "token_nll_quantiles": histogram_quantiles_with_overflow(
                counts=token_counts,
                edges=token_edges,
                overflow=sum(int(hist["overflow"]) for hist in token_histograms),
            ),
            "sequence_nll_mean": sequence_nll_mean,
            "sequence_nll_std": math.sqrt(
                max(0.0, sequence_nll_sq_sum / sequence_count - sequence_nll_mean**2)
            ),
            "sequence_nll_quantiles": histogram_quantiles_with_overflow(
                counts=sequence_counts,
                edges=sequence_edges,
                overflow=sum(int(hist["overflow"]) for hist in sequence_histograms),
            ),
            "ece": ece,
        }
    diagnostic_payloads = [
        json.dumps(artifact.get("checkpoint_diagnostics"), sort_keys=True, separators=(",", ":"))
        for artifact in artifacts
    ]
    present_diagnostics = [payload for payload in diagnostic_payloads if payload != "null"]
    if present_diagnostics:
        if len(present_diagnostics) != len(artifacts) or len(set(present_diagnostics)) != 1:
            raise ValueError("checkpoint diagnostics differ or are missing across ranks")
        merged["checkpoint_diagnostics"] = json.loads(present_diagnostics[0])
        for layer, routing_metrics in merged["routing_metrics_per_layer"].items():
            functional_router = merged["checkpoint_diagnostics"][layer][
                "functional_router"
            ]
            centroid_statistics = merged[
                "centroid_sufficient_statistics_per_layer"
            ][layer]
            if functional_router.get("status") == "not_applicable":
                merged["functional_alignment_per_layer"][layer] = {
                    "status": "not_applicable",
                    "reason": functional_router["reason"],
                }
                merged["centroid_reconstruction_override_per_layer"][layer] = {
                    "status": "not_applicable",
                    "reason": "forward selection uses geometric centroid state",
                }
            else:
                merged["functional_alignment_per_layer"][layer] = (
                    finalize_functional_alignment(
                        router_rows=torch.tensor(
                            functional_router["rows"], dtype=torch.float64
                        ),
                        unit_hidden_sum_per_expert=torch.tensor(
                            centroid_statistics["unit_hidden_sum_per_expert"],
                            dtype=torch.float64,
                        ),
                        assignment_counts=torch.tensor(
                            centroid_statistics["assignment_counts"],
                            dtype=torch.int64,
                        ),
                    )
                )
                sample_records = [
                    artifact.get("reconstruction_sample_per_layer", {}).get(layer)
                    for artifact in artifacts
                ]
                present_sample_records = [
                    record
                    for record in sample_records
                    if record is not None and int(record.get("token_count", 0)) > 0
                ]
                if not present_sample_records:
                    raise ValueError("functional reconstruction sample is globally empty")
                merged["centroid_reconstruction_override_per_layer"][layer] = (
                    finalize_reconstruction_override(
                        router_inputs=torch.cat(
                            [
                                torch.tensor(record["router_inputs"], dtype=torch.float32)
                                for record in present_sample_records
                            ]
                        ),
                        actual_indices=torch.cat(
                            [
                                torch.tensor(record["actual_indices"], dtype=torch.int64)
                                for record in present_sample_records
                            ]
                        ),
                        num_experts=len(
                            merged["expert_counts_per_layer"][layer]
                        ),
                        qb_iters=5,
                    )
                )
            bias_record = merged["checkpoint_diagnostics"][layer]["bias_distribution"]
            if bias_record.get("status") == "not_applicable":
                not_applicable = {
                    "status": "not_applicable",
                    "reason": bias_record["reason"],
                }
                routing_metrics["override_rate"] = dict(not_applicable)
                routing_metrics["unbiased_shadow_load"] = dict(not_applicable)
                routing_metrics["internalization_gap"] = dict(not_applicable)
                routing_metrics["bias_spread_ratio"] = {
                    "status": "not_applicable",
                    "reason": bias_record["reason"],
                }
            else:
                routing_metrics["bias_spread_ratio"] = compute_bias_spread_ratio(
                    bias=torch.tensor(bias_record["values"], dtype=torch.float64),
                    token_score_std_sum=float(
                        merged["routing_sufficient_statistics_per_layer"][layer][
                            "token_score_std_sum"
                        ]
                    ),
                    token_count=int(
                        merged["routing_sufficient_statistics_per_layer"][layer]["score_count"]
                    ),
                )
    signature_records = [artifact["route_signature_sample"] for artifact in artifacts]
    present_signature_records = [
        record for record in signature_records if int(record.get("sample_tokens", 0)) > 0
    ]
    layer_orders = {tuple(record["layer_order"]) for record in present_signature_records}
    if present_signature_records and len(layer_orders) != 1:
        raise ValueError("route signature sample layers differ across ranks")
    signature_counts: dict[str, int] = {}
    pattern_sample_identities: list[str] = []
    for record in signature_records:
        identities = list(record["sample_identities"])
        pattern_sample_identities.extend(identities)
        for route_identity, count in record["route_counts"].items():
            signature_counts[route_identity] = signature_counts.get(route_identity, 0) + int(count)
    pattern_sample_identities.sort(key=_canonical_global_probe_identity_key)
    signature_tokens = sum(int(record["sample_tokens"]) for record in signature_records)
    if sum(signature_counts.values()) != signature_tokens:
        raise ValueError("route signature sample does not conserve tokens")
    if signature_tokens:
        probabilities = torch.tensor(
            list(signature_counts.values()), dtype=torch.float64
        ) / signature_tokens
        merged["route_signature_sample"] = {
            "sample_tokens": signature_tokens,
            "layer_order": list(next(iter(layer_orders))),
            "sample_identities": pattern_sample_identities,
            "route_counts": dict(sorted(signature_counts.items())),
            "unique_count": len(signature_counts),
            "entropy": float(-(probabilities * probabilities.log()).sum().item()),
            "top_frequency_mass": max(signature_counts.values()) / signature_tokens,
        }
    else:
        merged["route_signature_sample"] = {
            "status": "not_run_no_sample_identities",
            "sample_tokens": 0,
            "layer_order": [],
            "sample_identities": [],
            "route_counts": {},
        }

    agreement_statistics: dict[str, dict[str, int]] = {}
    for artifact in artifacts:
        for key, record in artifact.get(
            "layer_pair_agreement_sufficient_statistics", {}
        ).items():
            target = agreement_statistics.setdefault(
                key,
                {
                    "tokens": 0,
                    "identical_topk_sets": 0,
                    "shared_assignments": 0,
                    "assignment_denominator": 0,
                },
            )
            for field in target:
                target[field] += int(record[field])
    merged["layer_pair_agreement"] = {
        key: {
            **record,
            "identical_topk_set_rate": record["identical_topk_sets"] / record["tokens"],
            "shared_assignment_rate": (
                record["shared_assignments"] / record["assignment_denominator"]
            ),
        }
        for key, record in sorted(agreement_statistics.items())
    }
    layer_order = merged["route_signature_sample"]["layer_order"]
    if (
        layer_order
        and "prediction_sufficient_statistics" in merged
        and merged["output_similarity_sufficient_statistics_per_layer"]
    ):
        shared_identities = merged["route_signature_sample"]["sample_identities"]
        prediction_identities = merged.get("prediction_sufficient_statistics", {}).get(
            "sample_identities"
        )
        pes_identities = {
            tuple(record["sample_identities"])
            for record in merged["output_similarity_sufficient_statistics_per_layer"].values()
        }
        if prediction_identities != shared_identities or pes_identities != {tuple(shared_identities)}:
            raise ValueError("prediction, routing-pattern, reconstruction, and PES samples differ")
        merged["shared_probe_identity"] = {
            "sample_tokens": len(pattern_sample_identities),
            "sample_identities": shared_identities,
            "consumers": ["prediction", "routing_patterns", "reconstruction", "PES"],
        }
    if len(layer_order) < 2:
        merged["layer_agreement_summary"] = {
            "status": "not_run_insufficient_sampled_layers"
        }
    else:
        adjacent_keys = [
            f"{left}->{right}" for left, right in zip(layer_order, layer_order[1:])
        ]
        merged["layer_agreement_summary"] = {
            "adjacent_mean": sum(
                merged["layer_pair_agreement"][key]["shared_assignment_rate"]
                for key in adjacent_keys
            ) / len(adjacent_keys),
            "first_last": merged["layer_pair_agreement"][
                f"{layer_order[0]}->{layer_order[-1]}"
            ]["shared_assignment_rate"],
            "expert_identity_boundary": "numeric expert IDs only; no semantic persistence claim",
        }
    if window_path is not None:
        with sqlite3.connect(window_path) as connection:
            row_count = int(connection.execute("SELECT COUNT(*) FROM windows").fetchone()[0])
        merged["window_artifact"] = {
            "schema_version": 1,
            "backend": "sqlite3",
            "path": str(window_path),
            "row_count": row_count,
            "max_in_memory_completed_window_rows": 0,
            "size_bytes": Path(window_path).stat().st_size,
        }
    return merged


def _window_load_summary_from_store(
    connection: sqlite3.Connection,
    *,
    layer: int,
    window_tokens: int,
    global_counts: torch.Tensor,
    bad_window_mard_thresholds: Iterable[float],
    expert_count: int,
) -> dict[str, Any]:
    where = "layer=? AND window_tokens=?"
    params = (int(layer), int(window_tokens))
    count = int(connection.execute(f"SELECT COUNT(*) FROM windows WHERE {where}", params).fetchone()[0])
    if count == 0:
        return {
            "mard_quantiles": {},
            "cv_quantiles": {},
            "maxvio_quantiles": {},
            "hot_expert_fraction": [],
            "hot_threshold_persistence_per_expert": {},
            "top_window_excess_contribution": {},
            "cancellation_ratio": None,
            "bad_window_fraction_by_mard_threshold": {},
        }
    thresholds = tuple(float(value) for value in bad_window_mard_thresholds)
    if not thresholds or any(value <= 0 for value in thresholds):
        raise ValueError("bad-window MARD thresholds must be positive")

    def quantiles(field: str) -> dict[str, float]:
        result: dict[str, float] = {}
        for percent in (50, 75, 90, 95, 99):
            position = (count - 1) * percent / 100.0
            lower = math.floor(position)
            upper = math.ceil(position)
            values = [
                float(
                    connection.execute(
                        f"SELECT {field} FROM windows WHERE {where} "
                        f"ORDER BY {field} LIMIT 1 OFFSET ?",
                        (*params, index),
                    ).fetchone()[0]
                )
                for index in (lower, upper)
            ]
            result[str(percent)] = values[0] + (values[1] - values[0]) * (position - lower)
        return result

    hot_counts = dict(
        connection.execute(
            f"SELECT hottest_expert, COUNT(*) FROM windows WHERE {where} GROUP BY hottest_expert",
            params,
        )
    )
    excess_total = float(
        connection.execute(f"SELECT COALESCE(SUM(excess), 0) FROM windows WHERE {where}", params).fetchone()[0]
    )
    top_contribution: dict[str, float | None] = {}
    for percent in (1, 5, 10):
        take = max(1, math.ceil(count * percent / 100.0))
        top = float(
            connection.execute(
                f"SELECT COALESCE(SUM(excess), 0) FROM "
                f"(SELECT excess FROM windows WHERE {where} ORDER BY excess DESC LIMIT ?)",
                (*params, take),
            ).fetchone()[0]
        )
        top_contribution[str(percent)] = top / excess_total if excess_total > 0 else None
    weighted_mard, total_weight = connection.execute(
        f"SELECT COALESCE(SUM(mard * assignment_weight), 0), "
        f"COALESCE(SUM(assignment_weight), 0) FROM windows WHERE {where}",
        params,
    ).fetchone()
    denominator = float(weighted_mard) / int(total_weight) if int(total_weight) else 0.0
    persistence: dict[str, list[float]] = {}
    for threshold in thresholds:
        counts = dict(
            connection.execute(
                "SELECT expert, COUNT(*) FROM window_expert_deviation "
                "WHERE layer=? AND window_tokens=? AND relative_deviation>? GROUP BY expert",
                (*params, threshold),
            )
        )
        persistence[str(threshold)] = [int(counts.get(expert, 0)) / count for expert in range(expert_count)]
    return {
        "mard_quantiles": quantiles("mard"),
        "cv_quantiles": quantiles("cv"),
        "maxvio_quantiles": quantiles("maxvio"),
        "hot_expert_fraction": [int(hot_counts.get(expert, 0)) / count for expert in range(expert_count)],
        "hot_threshold_persistence_per_expert": persistence,
        "top_window_excess_contribution": top_contribution,
        "cancellation_ratio": (
            float(finalize_expert_load(global_counts)["mard"]) / denominator
            if denominator > 0
            else None
        ),
        "bad_window_fraction_by_mard_threshold": {
            str(threshold): int(
                connection.execute(
                    f"SELECT COUNT(*) FROM windows WHERE {where} AND mard>?",
                    (*params, threshold),
                ).fetchone()[0]
            )
            / count
            for threshold in thresholds
        },
    }


def _stream_spilled_population_layer(
    artifacts: Iterable[Mapping[str, Any]],
    *,
    layer: str,
    expert_count: int,
    top_k: int,
    window_tokens: Iterable[int],
    bad_window_mard_thresholds: Iterable[float],
    lexical_min_token_count: int = 1,
    window_artifact_path: Path | None = None,
) -> dict[str, Any]:
    stores = [artifact.get("population_store") for artifact in artifacts]
    if any(store is None for store in stores):
        raise ValueError("population stores are missing on one or more ranks")
    connection = sqlite3.connect(":memory:")
    window_connection: sqlite3.Connection | None = None
    try:
        connection.execute("PRAGMA temp_store=FILE")
        aliases = []
        for index, store in enumerate(stores):
            path = Path(store["path"])
            if store.get("backend") != "sqlite3" or not path.is_file():
                raise ValueError("population store identity is invalid")
            alias = f"rank_{index}"
            connection.execute(f"ATTACH DATABASE ? AS {alias}", (str(path),))
            aliases.append(alias)

        category_union = " UNION ALL ".join(
            f"SELECT document_id, category FROM {alias}.document_categories WHERE layer={int(layer)}"
            for alias in aliases
        )
        conflict = connection.execute(
            f"SELECT document_id FROM ({category_union}) GROUP BY document_id "
            "HAVING COUNT(DISTINCT category) != 1 LIMIT 1"
        ).fetchone()
        if conflict is not None:
            raise ValueError("one D003 document maps to multiple categories across ranks")
        count_union = " UNION ALL ".join(
            f"SELECT document_id, expert, count FROM {alias}.documents WHERE layer={int(layer)}"
            for alias in aliases
        )
        document_query = f"""
            WITH categories AS (
                SELECT document_id, MIN(category) AS category
                FROM ({category_union}) GROUP BY document_id
            ), counts AS (
                SELECT document_id, expert, SUM(count) AS count
                FROM ({count_union}) GROUP BY document_id, expert
            )
            SELECT counts.document_id, categories.category, counts.expert, counts.count
            FROM counts JOIN categories USING(document_id)
            ORDER BY counts.document_id, counts.expert
        """
        category_rows = connection.execute(
            f"SELECT document_id, MIN(category) FROM ({category_union}) "
            "GROUP BY document_id ORDER BY document_id"
        ).fetchall()
        category_by_document = {
            str(document_id): str(category) for document_id, category in category_rows
        }
        _, shuffled_categories = _fixed_seed_shuffled_document_categories(
            category_by_document
        )
        shuffled_labels = iter(shuffled_categories)
        document_balanced: dict[str, torch.Tensor] = {}
        shuffled_token: dict[str, torch.Tensor] = {}
        shuffled_document: dict[str, torch.Tensor] = {}
        current_document: str | None = None
        current_category: str | None = None
        current_counts = torch.zeros(expert_count, dtype=torch.float64)

        def finish_document() -> None:
            nonlocal current_counts
            if current_document is None or current_category is None:
                return
            total = current_counts.sum()
            if total <= 0:
                raise ValueError("spilled document has no assignments")
            shuffled_category = str(next(shuffled_labels))
            normalized = current_counts / total
            document_balanced.setdefault(
                current_category, torch.zeros(expert_count, dtype=torch.float64)
            ).add_(normalized)
            shuffled_token.setdefault(
                shuffled_category, torch.zeros(expert_count, dtype=torch.float64)
            ).add_(current_counts)
            shuffled_document.setdefault(
                shuffled_category, torch.zeros(expert_count, dtype=torch.float64)
            ).add_(normalized)
            current_counts = torch.zeros(expert_count, dtype=torch.float64)

        for document_id, category, expert, count in connection.execute(document_query):
            if current_document is not None and document_id != current_document:
                finish_document()
            if document_id != current_document:
                current_document = str(document_id)
                current_category = str(category)
            current_counts[int(expert)] += int(count)
        finish_document()
        try:
            next(shuffled_labels)
        except StopIteration:
            pass
        else:
            raise ValueError("shuffled document labels did not conserve documents")

        sequence_token_union = " UNION ALL ".join(
            f"SELECT sequence_id, token_count FROM {alias}.sequence_tokens WHERE layer={int(layer)}"
            for alias in aliases
        )
        sequence_count_union = " UNION ALL ".join(
            f"SELECT sequence_id, expert, count FROM {alias}.sequence_counts WHERE layer={int(layer)}"
            for alias in aliases
        )
        duplicate_sequence = connection.execute(
            f"SELECT sequence_id FROM ({sequence_token_union}) GROUP BY sequence_id "
            "HAVING COUNT(*) != 1 LIMIT 1"
        ).fetchone()
        if duplicate_sequence is not None:
            raise ValueError("global sequence occurs on multiple population stores")
        sequence_query = f"""
            WITH tokens AS (
                SELECT sequence_id, SUM(token_count) AS token_count
                FROM ({sequence_token_union}) GROUP BY sequence_id
            ), counts AS (
                SELECT sequence_id, expert, SUM(count) AS count
                FROM ({sequence_count_union}) GROUP BY sequence_id, expert
            )
            SELECT counts.sequence_id, tokens.token_count, counts.expert, counts.count
            FROM counts JOIN tokens USING(sequence_id)
            ORDER BY counts.sequence_id, counts.expert
        """
        windows = {str(int(size)): [] for size in window_tokens}
        window_indices = {int(size): 0 for size in window_tokens}
        window_connection = (
            sqlite3.connect(window_artifact_path) if window_artifact_path is not None else None
        )
        pending_counts = {
            int(size): torch.zeros(expert_count, dtype=torch.int64)
            for size in window_tokens
        }
        pending_tokens = {int(size): 0 for size in window_tokens}
        current_sequence: int | None = None
        current_sequence_tokens = 0
        current_sequence_counts = torch.zeros(expert_count, dtype=torch.int64)
        sequence_global_counts = torch.zeros(expert_count, dtype=torch.int64)
        routed_tokens = 0

        def finish_sequence() -> None:
            nonlocal current_sequence_counts, routed_tokens
            if current_sequence is None:
                return
            if int(current_sequence_counts.sum()) != current_sequence_tokens * top_k:
                raise ValueError(f"spilled sequence conservation failed for layer {layer}")
            sequence_global_counts.add_(current_sequence_counts)
            routed_tokens += current_sequence_tokens
            for size in pending_counts:
                if pending_tokens[size] + current_sequence_tokens > size:
                    raise ValueError(f"window {size} is not aligned to canonical sequences")
                pending_counts[size].add_(current_sequence_counts)
                pending_tokens[size] += current_sequence_tokens
                if pending_tokens[size] == size:
                    counts = pending_counts[size].clone()
                    if window_connection is None:
                        windows[str(size)].append(counts.tolist())
                    else:
                        metrics = finalize_expert_load(counts)
                        window_index = window_indices[size]
                        assignment_weight = int(counts.sum().item())
                        window_connection.execute(
                            "INSERT INTO windows VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                            (
                                int(layer),
                                size,
                                window_index,
                                json.dumps(counts.tolist(), separators=(",", ":")),
                                float(metrics["mard"]),
                                float(metrics["cv"]),
                                float(metrics["maxvio"]),
                                int(metrics["hottest_expert_id"]),
                                float(metrics["total_variation"]) * assignment_weight,
                                assignment_weight,
                            ),
                        )
                        window_connection.executemany(
                            "INSERT INTO window_expert_deviation VALUES (?, ?, ?, ?, ?)",
                            [
                                (
                                    int(layer),
                                    size,
                                    window_index,
                                    expert,
                                    float(record["relative_deviation"]),
                                )
                                for expert, record in enumerate(metrics["per_expert"])
                            ],
                        )
                        window_indices[size] += 1
                    pending_counts[size].zero_()
                    pending_tokens[size] = 0
            current_sequence_counts = torch.zeros(expert_count, dtype=torch.int64)

        for sequence_id, token_count, expert, count in connection.execute(sequence_query):
            if current_sequence is not None and int(sequence_id) != current_sequence:
                finish_sequence()
            if int(sequence_id) != current_sequence:
                current_sequence = int(sequence_id)
                current_sequence_tokens = int(token_count)
            current_sequence_counts[int(expert)] += int(count)
        finish_sequence()
        if lexical_min_token_count <= 0:
            raise ValueError("lexical minimum token count must be positive")
        lexical_union = " UNION ALL ".join(
            f"SELECT token_id, expert, count FROM {alias}.lexical_counts WHERE layer={int(layer)}"
            for alias in aliases
        )
        lexical_joint = f"""
            SELECT token_id, expert, SUM(count) AS count
            FROM ({lexical_union}) GROUP BY token_id, expert
        """
        unique_total, assignment_total = connection.execute(
            f"SELECT COUNT(DISTINCT token_id), COALESCE(SUM(count), 0) FROM ({lexical_joint})"
        ).fetchone()
        if int(assignment_total) != int(sequence_global_counts.sum().item()):
            raise ValueError("lexical token counts do not conserve actual assignments")
        threshold = int(lexical_min_token_count) * int(top_k)
        eligible = f"""
            SELECT joint.token_id, joint.expert, joint.count, totals.token_total
            FROM ({lexical_joint}) AS joint
            JOIN (
                SELECT token_id, SUM(count) AS token_total
                FROM ({lexical_joint}) GROUP BY token_id
                HAVING SUM(count) >= {threshold}
            ) AS totals USING(token_id)
        """
        unique_included, included_assignments = connection.execute(
            f"SELECT COUNT(DISTINCT token_id), COALESCE(SUM(count), 0) FROM ({eligible})"
        ).fetchone()
        included_assignments = int(included_assignments)
        expert_totals = torch.zeros(expert_count, dtype=torch.float64)
        for expert, count in connection.execute(
            f"SELECT expert, SUM(count) FROM ({eligible}) GROUP BY expert"
        ):
            expert_totals[int(expert)] = int(count)
        token_entropy = 0.0
        mutual_information = 0.0
        previous_token: int | None = None
        if included_assignments > 0:
            for token_id, expert, count, token_total in connection.execute(
                f"SELECT token_id, expert, count, token_total FROM ({eligible}) "
                "ORDER BY token_id, expert"
            ):
                if int(token_id) != previous_token:
                    token_probability = int(token_total) / included_assignments
                    token_entropy -= token_probability * math.log(token_probability)
                    previous_token = int(token_id)
                joint_probability = int(count) / included_assignments
                expert_probability = float(expert_totals[int(expert)].item()) / included_assignments
                token_probability = int(token_total) / included_assignments
                mutual_information += joint_probability * math.log(
                    joint_probability / (token_probability * expert_probability)
                )
        positive_experts = expert_totals[expert_totals > 0] / max(included_assignments, 1)
        expert_entropy = float(
            -(positive_experts * positive_experts.log()).sum().item()
        )
        normalized_mutual_information = (
            mutual_information / math.sqrt(token_entropy * expert_entropy)
            if token_entropy > 0 and expert_entropy > 0
            else None
        )
        lexical_metrics = {
            "minimum_token_count": int(lexical_min_token_count),
            "unique_token_ids_total": int(unique_total),
            "unique_token_ids_included": int(unique_included),
            "unique_vocabulary_coverage": (
                int(unique_included) / int(unique_total) if int(unique_total) else 0.0
            ),
            "token_occurrences_total": int(assignment_total) // int(top_k),
            "token_occurrences_included": included_assignments // int(top_k),
            "token_occurrence_coverage": (
                included_assignments / int(assignment_total) if int(assignment_total) else 0.0
            ),
            "mutual_information": mutual_information,
            "normalized_mutual_information": normalized_mutual_information,
            "token_id_entropy": token_entropy,
            "expert_entropy": expert_entropy,
            "label_source": "canonical_tokenizer_token_id",
        }
        window_summaries = {}
        if window_connection is not None:
            window_connection.commit()
            window_summaries = {
                str(size): _window_load_summary_from_store(
                    window_connection,
                    layer=int(layer),
                    window_tokens=int(size),
                    global_counts=sequence_global_counts,
                    bad_window_mard_thresholds=bad_window_mard_thresholds,
                    expert_count=expert_count,
                )
                for size in window_tokens
            }
            window_connection.close()
            window_connection = None
            windows = {}
        return {
            "document_balanced_joint": document_balanced,
            "shuffled_token_joint": shuffled_token,
            "shuffled_document_joint": shuffled_document,
            "window_table": windows,
            "window_summaries": window_summaries,
            "sequence_global_counts": sequence_global_counts,
            "routed_tokens": routed_tokens,
            "lexical_token_identity_exact": lexical_metrics,
        }
    finally:
        if window_connection is not None:
            window_connection.close()
        connection.close()


def write_json_artifact_atomic(path: str | Path, value: Mapping[str, Any]) -> str:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    fd, temporary_name = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    stored = json.loads(target.read_text(encoding="utf-8"))
    if stored != value:
        raise RuntimeError(f"artifact readback differs from written values: {target}")
    return str(target)


@contextmanager
def observe_dispatch(
    owner: Any,
    observations: MutableSequence[DispatchObservation],
    *,
    layer_getter: Callable[[], int | None],
    on_observation: Callable[[DispatchObservation], None] | None = None,
    score_getter: Callable[[], tuple[Any, Any, str | None]] | None = None,
) -> Iterator[None]:
    """Observe one manifest-selected dispatch endpoint without control-flow guessing."""
    original = getattr(owner, "moe_general_routing_inputs", None)
    if not callable(original):
        raise RuntimeError("selected family dispatch endpoint is unavailable")

    @wraps(original)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        result = original(*args, **kwargs)
        base_scores, selection_scores, score_convention = (
            score_getter() if score_getter is not None else (None, None, None)
        )
        observation = DispatchObservation(
            layer=layer_getter(),
            token_indices=kwargs.get("token_indices"),
            expert_indices=kwargs["expert_indices"],
            router_scores=kwargs["router_scores"],
            base_scores=base_scores,
            selection_scores=selection_scores,
            score_convention=score_convention,
            router_inputs=kwargs.get("x"),
        )
        if on_observation is None:
            observations.append(observation)
        else:
            on_observation(observation)
        return result

    owner.moe_general_routing_inputs = wrapper
    try:
        yield
    finally:
        if owner.moe_general_routing_inputs is not wrapper:
            raise RuntimeError("selected family dispatch endpoint changed before restore")
        owner.moe_general_routing_inputs = original


def applicability_ledger() -> dict[str, dict[str, str]]:
    return {
        "pos": {"status": "NOT_RUN_MISSING_GOLD_LABELS"},
        "capability": {"status": "NOT_RUN_MISSING_BENCHMARK"},
        "ssi": {"status": "NOT_RUN_OUT_OF_SCOPE_REQUIRES_TRAINING"},
    }


def project_suite_headlines(global_artifact: Mapping[str, Any]) -> dict[str, float | int]:
    """Select canonical numeric W&B headlines from the accepted global artifact."""
    if global_artifact.get("validation_status") != _VALIDATED_GLOBAL:
        raise ValueError("projector requires a validated global artifact")
    output: dict[str, float | int] = {}

    def add(path: str, value: Any) -> None:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            output[path] = value

    for layer, metrics in global_artifact.get("load_metrics_per_layer", {}).items():
        for field in ("maxvio", "mard", "cv"):
            add(f"val/checkpoint_metrics/layer_{layer}/load/{field}", metrics.get(field))
    for layer, metrics in global_artifact.get("routing_metrics_per_layer", {}).items():
        for field in (
            "margin_mean",
            "gain_sum_mean",
            "selected_gain_entropy_mean",
            "override_rate",
            "bias_spread_ratio",
        ):
            add(f"val/checkpoint_metrics/layer_{layer}/routing/{field}", metrics.get(field))
    for layer, metrics in global_artifact.get(
        "output_similarity_metrics_per_layer", {}
    ).items():
        add(f"val/checkpoint_metrics/layer_{layer}/output/pes_mean", metrics.get("pes_mean"))
    for field in (
        "top1_accuracy",
        "top5_accuracy",
        "top10_accuracy",
        "sequence_nll_mean",
        "sequence_nll_std",
        "ece",
    ):
        add(
            f"val/checkpoint_metrics/prediction/{field}",
            global_artifact.get("prediction_metrics", {}).get(field),
        )
    return output


def _numeric_unit_and_denominator(metric_name: str) -> tuple[str, str]:
    name = metric_name.lower()
    if any(fragment in name for fragment in ("count", "assignments", "tokens", "denominator")):
        return "count", "none_additive_count"
    if any(
        fragment in name
        for fragment in ("rate", "fraction", "accuracy", "purity", "normalized", "top_mass")
    ):
        return "fraction", "population_named_by_metric_path"
    if "entropy" in name:
        return "nat", "normalized_distribution_named_by_metric_path"
    return "native_metric_unit", "population_named_by_metric_path"


def serialize_numeric_artifact(
    value: Mapping[str, Any],
    *,
    population_type: str,
    population_identity: str,
    data_identity: Mapping[str, Any],
    checkpoint_identity: str,
    evaluator_identity: Mapping[str, Any],
) -> dict[str, Any]:
    expected_status = _VALIDATED_GLOBAL if population_type == "full" else _VALIDATED_LOCAL
    if value.get("validation_status") != expected_status:
        raise ValueError(
            "numeric serializer requires a validated global artifact"
            if expected_status == _VALIDATED_GLOBAL
            else "numeric serializer requires a validated local artifact"
        )
    numeric_records: list[dict[str, Any]] = []
    descriptive_metadata: dict[str, Any] = {}
    sampled_prefixes: dict[str, list[str]] = {}
    for owner_name in (
        "output_similarity_sufficient_statistics_per_layer",
        "output_similarity_metrics_per_layer",
    ):
        for layer, record in value.get(owner_name, {}).items():
            if isinstance(record, Mapping) and isinstance(record.get("sample_identities"), list):
                sampled_prefixes[f"{owner_name}/{layer}"] = record["sample_identities"]
    prediction_record = value.get("prediction_sufficient_statistics")
    if isinstance(prediction_record, Mapping) and isinstance(
        prediction_record.get("sample_identities"), list
    ):
        sampled_prefixes["prediction_sufficient_statistics"] = prediction_record[
            "sample_identities"
        ]
        sampled_prefixes["prediction_metrics"] = prediction_record["sample_identities"]
    route_sample = value.get("route_signature_sample")
    if isinstance(route_sample, Mapping) and isinstance(route_sample.get("sample_identities"), list):
        for prefix in (
            "route_signature_sample",
            "layer_pair_agreement",
            "layer_agreement_summary",
            "centroid_reconstruction_override_per_layer",
            "reconstruction_sample_per_layer",
        ):
            sampled_prefixes[prefix] = route_sample["sample_identities"]

    def numeric_denominator(path: str) -> tuple[str, str]:
        name = path.lower()
        if name.endswith("cosine_matrix") or "output_feature_" in name or "pes_" in name:
            return "native_metric_unit", "shared_probe_tokens"
        if "prediction" in name:
            return _numeric_unit_and_denominator(path)[0], "shared_probe_shifted_targets"
        if "window" in name:
            return _numeric_unit_and_denominator(path)[0], "routed_tokens_in_named_window"
        if "document_balanced" in name:
            return _numeric_unit_and_denominator(path)[0], "D003_documents"
        if "category" in name:
            return _numeric_unit_and_denominator(path)[0], "actual_D003_assignments"
        if any(fragment in name for fragment in ("score", "margin", "gain")):
            return _numeric_unit_and_denominator(path)[0], "actual_routed_tokens"
        if "load" in name or "expert_counts" in name:
            return _numeric_unit_and_denominator(path)[0], "actual_dispatch_assignments"
        return _numeric_unit_and_denominator(path)

    def python_numeric_dtype(item: Any) -> torch.dtype | None:
        if isinstance(item, complex):
            return torch.complex128
        if isinstance(item, float):
            return torch.float64
        if isinstance(item, (list, tuple)):
            dtype = None
            for child in item:
                child_dtype = python_numeric_dtype(child)
                if child_dtype == torch.complex128:
                    return child_dtype
                if child_dtype == torch.float64:
                    dtype = child_dtype
            return dtype
        return None

    def add_numeric(path: str, data: Any) -> bool:
        if isinstance(data, bool):
            return False
        try:
            tensor = torch.as_tensor(data, dtype=python_numeric_dtype(data))
        except (TypeError, ValueError, RuntimeError):
            return False
        if tensor.dtype == torch.bool or not (
            tensor.is_floating_point() or tensor.is_complex() or tensor.dtype in {
                torch.int8,
                torch.int16,
                torch.int32,
                torch.int64,
                torch.uint8,
            }
        ):
            return False
        if tensor.numel() and not torch.isfinite(tensor).all():
            raise ValueError(f"numeric artifact contains non-finite data: {path}")
        unit, denominator = numeric_denominator(path)
        sample_identities = next(
            (
                identities
                for prefix, identities in sorted(
                    sampled_prefixes.items(), key=lambda item: len(item[0]), reverse=True
                )
                if path == prefix or path.startswith(prefix + "/")
            ),
            None,
        )
        normalized_data = tensor.item() if tensor.ndim == 0 else tensor.tolist()
        checkpoint_state = path == "checkpoint_diagnostics" or path.startswith(
            "checkpoint_diagnostics/"
        )
        record = {
            "schema_version": NUMERIC_ARTIFACT_SCHEMA_VERSION,
            "metric_name": path,
            "axes": resolve_numeric_metric_axes(path, tensor.shape),
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype).removeprefix("torch."),
            "unit": unit,
            "denominator": denominator,
            "applicability": "applicable",
            "population_type": (
                "sampled"
                if sample_identities is not None
                else "checkpoint_state"
                if checkpoint_state
                else population_type
            ),
            "population_identity": (
                {"kind": "shared_probe", "identities": sample_identities}
                if sample_identities is not None
                else checkpoint_identity
                if checkpoint_state
                else population_identity
            ),
            "data_identity": dict(data_identity),
            "checkpoint_identity": checkpoint_identity,
            "evaluator_identity": dict(evaluator_identity),
            "metric_class": "observational",
            "causal_status": "non_causal",
            "intervention_spec": "none",
            "label_source": (
                "D003 metadata.category" if "category" in path.lower() else "none"
            ),
            "aggregation": "derived_from_named_sufficient_statistics",
            "cost": "validation_only",
            "claim_boundary": "frozen-forward diagnostic; no causal claim",
            "data": normalized_data,
        }
        validate_numeric_record(record)
        numeric_records.append(record)
        return True

    def visit(path: str, item: Any) -> None:
        if isinstance(item, Mapping):
            for key, child in item.items():
                visit(f"{path}/{key}" if path else str(key), child)
            return
        if isinstance(item, (list, tuple)):
            if item and add_numeric(path, item):
                return
            if not item:
                descriptive_metadata[path] = []
                return
            for index, child in enumerate(item):
                visit(f"{path}/{index}", child)
            return
        if isinstance(item, (int, float)) and not isinstance(item, bool):
            add_numeric(path, item)
            return
        descriptive_metadata[path] = item

    visit("", value)
    return {
        "schema_version": NUMERIC_ARTIFACT_SCHEMA_VERSION,
        "numeric_records": numeric_records,
        "descriptive_metadata": descriptive_metadata,
    }


def validate_numeric_record(record: Mapping[str, Any]) -> None:
    missing = sorted(REQUIRED_NUMERIC_RECORD_FIELDS - set(record))
    if missing:
        raise ValueError("missing required numeric record fields: " + ", ".join(missing))
    if record["applicability"] != "applicable":
        raise ValueError("numeric records must be applicable")
    if list(record["shape"]) != list(torch.as_tensor(record["data"]).shape):
        raise ValueError("numeric record shape does not match data")
    expected_axes = resolve_numeric_metric_axes(record["metric_name"], record["shape"])
    if list(record["axes"]) != expected_axes:
        raise ValueError("numeric record axes differ from the declared metric schema")


def validate_wandb_identity(
    *,
    entity: str,
    project: str,
    group: str,
    job_type: str,
    display_name: str,
    output_leaf: str,
    service_run_id: str,
    existing_service_run_ids: set[str],
    historical_training_run_ids: set[str],
) -> None:
    if (entity, project, group) != (
        SUITE_WANDB_ENTITY,
        SUITE_WANDB_PROJECT,
        SUITE_VISIBLE_IDENTITY,
    ):
        raise ValueError("W&B project or group is not canonical")
    job_role = suite_job_role(job_type)
    expected_infix = f"--{job_role}--attempt-"
    if not display_name.startswith(f"{SUITE_VISIBLE_IDENTITY}--") or expected_infix not in display_name:
        raise ValueError("W&B display name is not canonical")
    if output_leaf != display_name:
        raise ValueError("W&B output leaf must equal the display name")
    for value in (group, job_type, display_name, output_leaf, service_run_id):
        require_suite_visible_identity(value)
    if service_run_id in historical_training_run_ids:
        raise ValueError("W&B service run ID reuses a historical training ID")
    if service_run_id in existing_service_run_ids:
        raise ValueError("W&B service run ID is not fresh")


def build_comparison_contract(
    *,
    dataset_manifest_path: str,
    dataset_manifest_files: Iterable[str],
    tokenizer_path: str,
    tokenizer_configuration: Mapping[str, Any],
    seq_len: int,
    precision: str,
    population_identity: Mapping[str, Any],
    probe_identities: Iterable[str],
    evaluator_identity: Mapping[str, Any],
    runtime_compatibility: Mapping[str, Any],
    runtime_provenance: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Separate semantic comparison identity from descriptive allocation facts."""
    provenance = dict(runtime_provenance)
    required_runtime_fields = {
        "python",
        "torch",
        "cuda_runtime",
        "cuda_visible_devices",
        "gpu_names",
        "world_size",
        "per_gpu_batch_size",
    }
    missing = sorted(required_runtime_fields - set(provenance))
    if missing:
        raise ValueError(
            "runtime provenance is missing comparison evidence: " + ", ".join(missing)
        )
    world_size = int(provenance["world_size"])
    batch_size = int(provenance["per_gpu_batch_size"])
    if world_size <= 0 or batch_size <= 0:
        raise ValueError("runtime world size and per-GPU batch must be positive")
    visible_devices = [
        value.strip()
        for value in str(provenance["cuda_visible_devices"] or "").split(",")
        if value.strip()
    ]
    gpu_names = [str(value) for value in provenance["gpu_names"]]
    required_compatibility_fields = {
        "hardware_class",
        "python_abi",
        "torch_release",
        "cuda_major",
    }
    compatibility = {
        str(key): str(value) for key, value in runtime_compatibility.items()
    }
    if set(compatibility) != required_compatibility_fields:
        raise ValueError("runtime compatibility contract is incomplete")
    hardware_class = compatibility["hardware_class"]

    def release_prefix(value: Any, components: int) -> str:
        match = re.match(r"^(\d+(?:\.\d+)+)", str(value))
        if match is None:
            raise ValueError(f"runtime version is not parseable: {value!r}")
        parts = match.group(1).split(".")
        if len(parts) < components:
            raise ValueError(f"runtime version lacks {components} components: {value!r}")
        return ".".join(parts[:components])

    observed_compatibility = {
        "hardware_class": hardware_class,
        "python_abi": release_prefix(provenance["python"], 2),
        "torch_release": release_prefix(provenance["torch"], 2),
        "cuda_major": release_prefix(provenance["cuda_runtime"], 1),
    }
    if observed_compatibility != compatibility:
        raise ValueError(
            "runtime versions do not satisfy the suite compatibility contract"
        )
    schema_identity = {
        "schema_version": NUMERIC_ARTIFACT_SCHEMA_VERSION,
        "required_numeric_record_fields": sorted(REQUIRED_NUMERIC_RECORD_FIELDS),
        "metric_axes_schema": [
            {"path_pattern": pattern, "axes": list(axes)}
            for pattern, axes in NUMERIC_METRIC_AXES_SCHEMA
        ],
    }
    semantic_contract = {
        "dataset_manifest_path": str(dataset_manifest_path),
        "dataset_manifest_files": list(map(str, dataset_manifest_files)),
        "tokenizer_path": str(tokenizer_path),
        "tokenizer_configuration": dict(tokenizer_configuration),
        "seq_len": int(seq_len),
        "precision": str(precision),
        "population_identity": dict(population_identity),
        "probe_identities": list(map(str, probe_identities)),
        "schema_identity": schema_identity,
        "evaluator_identity": dict(evaluator_identity),
        "reduction_identity": EXACT_GLOBAL_REDUCTION_IDENTITY,
        "hardware_class": hardware_class,
        "runtime_compatibility": compatibility,
    }
    provenance["gpu_uuids"] = visible_devices
    provenance["hardware_class"] = hardware_class
    provenance["compatibility"] = observed_compatibility
    return semantic_contract, provenance


def validate_comparison_contracts(contracts: Iterable[Mapping[str, Any]]) -> None:
    contracts = list(contracts)
    if len(contracts) != 6:
        raise ValueError("the comparison contract requires exactly six methods")
    reference = contracts[0]
    for field in COMPARISON_FIELDS:
        if field not in reference:
            raise ValueError(f"comparison contract is missing {field}")
        for index, contract in enumerate(contracts[1:], start=1):
            if contract.get(field) != reference[field]:
                raise ValueError(f"comparison contract mismatch for {field} at method {index}")


def validate_persisted_comparison_manifests(paths: Iterable[str | Path]) -> None:
    manifests = [
        json.loads(Path(path).read_text(encoding="utf-8")) for path in paths
    ]
    if len(manifests) != 6:
        raise ValueError("persisted comparison requires exactly six manifests")
    methods = [manifest.get("method") for manifest in manifests]
    if any(not isinstance(method, str) or not method for method in methods) or len(
        set(methods)
    ) != 6:
        raise ValueError("persisted comparison requires six distinct methods")
    contracts = [manifest.get("comparison_contract") for manifest in manifests]
    if any(not isinstance(contract, Mapping) for contract in contracts):
        raise ValueError("persisted manifest is missing its comparison contract")
    validate_comparison_contracts(contracts)


def _validated_suite_numeric_records(
    manifest: Mapping[str, Any],
) -> tuple[Path, list[dict[str, Any]]]:
    artifact_files = manifest.get("artifact_files")
    global_path_value = manifest.get("global_artifact_path")
    if not isinstance(artifact_files, Mapping) or not isinstance(global_path_value, str):
        raise ValueError("suite comparison manifest is missing numeric artifact ownership")
    inventory = artifact_files.get("dispatch-global.json")
    if not isinstance(inventory, Mapping):
        raise ValueError("suite comparison manifest is missing its global artifact inventory")
    global_path = Path(global_path_value).resolve()
    if global_path.name != "dispatch-global.json" or inventory != {
        "path": str(global_path),
        "size_bytes": global_path.stat().st_size,
        "mtime_ns": global_path.stat().st_mtime_ns,
    }:
        raise ValueError("suite comparison global artifact inventory changed")
    artifact = json.loads(global_path.read_text(encoding="utf-8"))
    if set(artifact) != {"schema_version", "numeric_records", "descriptive_metadata"}:
        raise ValueError("suite comparison numeric artifact envelope is not exact")
    if artifact["schema_version"] != NUMERIC_ARTIFACT_SCHEMA_VERSION:
        raise ValueError("suite comparison numeric artifact schema is unsupported")
    records = artifact["numeric_records"]
    if not isinstance(records, list) or not isinstance(
        artifact["descriptive_metadata"], Mapping
    ):
        raise ValueError("suite comparison numeric artifact payload types are invalid")
    comparison_contract = manifest["comparison_contract"]
    checkpoint = manifest.get("checkpoint")
    dataset = manifest.get("dataset")
    if not isinstance(checkpoint, Mapping) or not isinstance(dataset, Mapping):
        raise ValueError("suite comparison manifest identities are incomplete")
    expected_data_identity = {
        "manifest_path": dataset.get("manifest"),
        "files": dataset.get("manifest_files"),
    }
    names: list[str] = []
    validated: list[dict[str, Any]] = []
    for record in records:
        if not isinstance(record, Mapping):
            raise ValueError("suite comparison numeric record is not a mapping")
        validate_numeric_record(record)
        if record["schema_version"] != NUMERIC_ARTIFACT_SCHEMA_VERSION:
            raise ValueError("suite comparison numeric record schema is unsupported")
        if record["evaluator_identity"] != comparison_contract["evaluator_identity"]:
            raise ValueError("suite comparison numeric evaluator identity differs")
        if record["checkpoint_identity"] != checkpoint.get("path"):
            raise ValueError("suite comparison numeric checkpoint identity differs")
        if record["data_identity"] != expected_data_identity:
            raise ValueError("suite comparison numeric data identity differs")
        names.append(str(record["metric_name"]))
        validated.append(dict(record))
    if len(names) != len(set(names)):
        raise ValueError("suite comparison numeric metric names are duplicated")
    return global_path, validated


def _direct_identity(value: Any) -> Any:
    if isinstance(value, Mapping):
        return tuple(
            (str(key), _direct_identity(child))
            for key, child in sorted(value.items(), key=lambda item: str(item[0]))
        )
    if isinstance(value, (list, tuple)):
        return tuple(_direct_identity(child) for child in value)
    return value


def _build_suite_numeric_join(
    manifests: Mapping[str, Mapping[str, Any]],
    *,
    method_order: tuple[str, ...],
) -> dict[str, Any]:
    records_by_method: dict[str, dict[str, dict[str, Any]]] = {}
    ordered_metric_names: list[str] = []
    seen_metric_names: set[str] = set()
    numeric_sources: dict[str, dict[str, Any]] = {}
    applicability: dict[str, Any] = {}
    for method in method_order:
        manifest = manifests[method]
        global_path, records = _validated_suite_numeric_records(manifest)
        records_by_method[method] = {
            str(record["metric_name"]): record for record in records
        }
        for record in records:
            metric_name = str(record["metric_name"])
            if metric_name not in seen_metric_names:
                seen_metric_names.add(metric_name)
                ordered_metric_names.append(metric_name)
        numeric_sources[method] = {
            "path": str(global_path),
            "size_bytes": global_path.stat().st_size,
            "mtime_ns": global_path.stat().st_mtime_ns,
            "record_count": len(records),
            "checkpoint_identity": manifest["checkpoint"]["path"],
        }
        if manifest.get("applicability") != applicability_ledger():
            raise ValueError("suite comparison applicability ledger differs")
        applicability[method] = manifest["applicability"]

    metadata_profiles: list[dict[str, Any]] = []
    profile_indices: dict[Any, int] = {}
    metric_rows: list[dict[str, Any]] = []
    record_gaps: list[dict[str, Any]] = []
    scalar_metric_count = 0
    for metric_name in ordered_metric_names:
        present = {
            method: records_by_method[method][metric_name]
            for method in method_order
            if metric_name in records_by_method[method]
        }
        reference = next(iter(present.values()))
        reference_keys = set(reference)
        checkpoint_state = reference["population_type"] == "checkpoint_state"
        excluded_metadata_fields = {"data", "checkpoint_identity", "metric_name"}
        if checkpoint_state:
            excluded_metadata_fields.add("population_identity")
        metadata_by_method: dict[str, dict[str, Any]] = {}
        for method, record in present.items():
            if set(record) != reference_keys:
                raise ValueError(
                    f"suite comparison numeric record keys differ for {metric_name}: {method}"
                )
            metadata_by_method[method] = {
                key: value
                for key, value in record.items()
                if key not in excluded_metadata_fields
            }
        reference_metadata = next(iter(metadata_by_method.values()))
        shape_variant = False
        for method, metadata in metadata_by_method.items():
            if {
                key: value for key, value in metadata.items() if key != "shape"
            } != {
                key: value for key, value in reference_metadata.items() if key != "shape"
            }:
                raise ValueError(
                    f"suite comparison numeric metadata differs for {metric_name}: {method}"
                )
            if metadata["shape"] != reference_metadata["shape"]:
                shape_variant = True
        if shape_variant and list(reference["shape"]) == []:
            raise ValueError(f"suite comparison scalar shape differs for {metric_name}")
        metric_profile_indices: dict[str, int] = {}
        for method, metadata in metadata_by_method.items():
            profile_identity = _direct_identity(metadata)
            profile_index = profile_indices.get(profile_identity)
            if profile_index is None:
                profile_index = len(metadata_profiles)
                profile_indices[profile_identity] = profile_index
                metadata_profiles.append(metadata)
            metric_profile_indices[method] = profile_index
        missing_methods = [method for method in method_order if method not in present]
        if missing_methods:
            record_gaps.append(
                {"metric_name": metric_name, "missing_methods": missing_methods}
            )
        row: dict[str, Any] = {
            "metric_name": metric_name,
            "metadata_profiles": [
                metric_profile_indices.get(method) for method in method_order
            ],
            "present_methods": [method for method in method_order if method in present],
            "join_status": (
                "SOURCE_LINKED_SHAPE_VARIANT"
                if shape_variant
                else "SCALAR_VALUES"
                if list(reference["shape"]) == []
                else "SOURCE_LINKED"
            ),
        }
        if list(reference["shape"]) == []:
            scalar_metric_count += 1
            row["scalar_values"] = [
                present[method]["data"] if method in present else None
                for method in method_order
            ]
        if checkpoint_state:
            row["population_identities"] = [
                present[method]["population_identity"] if method in present else None
                for method in method_order
            ]
        metric_rows.append(row)
    return {
        "method_order": list(method_order),
        "numeric_sources": numeric_sources,
        "metadata_profiles": metadata_profiles,
        "metric_rows": metric_rows,
        "metric_count": len(metric_rows),
        "scalar_metric_count": scalar_metric_count,
        "non_scalar_metric_count": len(metric_rows) - scalar_metric_count,
        "record_gaps": record_gaps,
        "record_gap_count": len(record_gaps),
        "applicability": applicability,
        "comparison_mode": "exact_source_values_no_tolerance",
    }


def finalize_persisted_suite_comparison(
    paths: Iterable[str | Path],
    output_path: str | Path,
    *,
    expected_methods: Iterable[str],
) -> dict[str, Any]:
    """Validate six explicit full manifests and atomically persist their verdict."""
    manifest_paths = [Path(path).resolve() for path in paths]
    validate_persisted_comparison_manifests(manifest_paths)
    manifests = [json.loads(path.read_text(encoding="utf-8")) for path in manifest_paths]
    if any(
        suite_job_role(str(manifest.get("job_type"))) != "validation-full"
        for manifest in manifests
    ):
        raise ValueError("suite comparison accepts validation-full manifests only")
    by_method = {manifest["method"]: (path, manifest) for path, manifest in zip(
        manifest_paths, manifests, strict=True
    )}
    expected_methods = tuple(expected_methods)
    if len(expected_methods) != 6 or len(set(expected_methods)) != 6:
        raise ValueError("suite contract must define exactly six distinct methods")
    if set(by_method) != set(expected_methods):
        raise ValueError("suite comparison methods do not match the canonical six")
    result = {
        "schema_version": 2,
        "verdict": "PASS",
        "inputs": [
            {
                "method": method,
                "path": str(by_method[method][0]),
                "size_bytes": by_method[method][0].stat().st_size,
                "modified_ns": by_method[method][0].stat().st_mtime_ns,
            }
            for method in expected_methods
        ],
        "comparison_contract": by_method[expected_methods[0]][1]["comparison_contract"],
        "numeric_join": _build_suite_numeric_join(
            {method: by_method[method][1] for method in expected_methods},
            method_order=expected_methods,
        ),
    }
    write_json_artifact_atomic(output_path, result)
    return result


if __name__ == "__main__":
    from flame.anonymous_moe_wikitext_ppl_runtime import main as wikitext_ppl_main

    wikitext_ppl_main()
