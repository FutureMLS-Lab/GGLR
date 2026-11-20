"""Geometry-only records for the six immutable Formal V3 checkpoints.

This module owns no model forward and never reroutes. Its input is the
authoritative dispatch observed by the copied validation wrapper.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import random
from typing import Any

import torch


GEOMETRY_SCHEMA_VERSION = 1
GEOMETRY_SAMPLE_SEED = 20260814
GEOMETRY_SAMPLE_TOKENS = 8192
GEOMETRY_PROBE_TOKENS = 1024
GEOMETRY_SOURCE_SEQUENCES = 3
CATEGORY_SHUFFLE_SEED = 20260814
GEOMETRY_KIND = "six_checkpoint_geometric_atlas"
EXCLUDED_LEGACY_KEYS = frozenset(
    {
        "load_metrics_per_layer",
        "prediction_metrics",
        "prediction_sufficient_statistics",
        "routing_sufficient_statistics_per_layer",
        "routing_metrics_per_layer",
        "window_counts_per_layer",
        "window_load_metrics_per_layer",
        "population_store",
        "reconstruction_sample_per_layer",
        "centroid_reconstruction_override_per_layer",
        "checkpoint_diagnostics",
        "comparison_contract",
        "comparison_validation",
    }
)


def identity_key(identity: str) -> tuple[int, int, int]:
    """Sort stable D003 identities in sequence, position, token order."""
    parts = str(identity).split(":")
    if len(parts) != 3:
        raise ValueError("geometry identity must be sequence:position:token")
    try:
        value = tuple(int(part) for part in parts)
    except ValueError as error:
        raise ValueError("geometry identity must contain three integers") from error
    if any(part < 0 for part in value):
        raise ValueError("geometry identity values must be nonnegative")
    return value


def fixed_geometry_offsets(
    *,
    source_sequences: int = GEOMETRY_SOURCE_SEQUENCES,
    sequence_length: int,
    sample_tokens: int = GEOMETRY_SAMPLE_TOKENS,
    seed: int = GEOMETRY_SAMPLE_SEED,
) -> tuple[int, ...]:
    """Choose the canonical shifted-token offsets without runtime collectives."""
    shifted = int(sequence_length) - 1
    if source_sequences <= 0 or shifted <= 0 or sample_tokens <= 0:
        raise ValueError("geometry sample dimensions must be positive")
    candidates = int(source_sequences) * shifted
    if sample_tokens > candidates:
        raise ValueError("geometry sample exceeds its shifted-token source population")
    return tuple(sorted(random.Random(int(seed)).sample(range(candidates), sample_tokens)))


def local_geometry_sample_rows(
    *,
    token_sequences: Sequence[Sequence[int]],
    sequence_ids: Sequence[int],
    sequence_length: int,
    sample_tokens: int = GEOMETRY_SAMPLE_TOKENS,
    seed: int = GEOMETRY_SAMPLE_SEED,
    source_sequences: int = GEOMETRY_SOURCE_SEQUENCES,
) -> tuple[list[str], torch.Tensor]:
    """Return this rank's canonical sample identities and flattened local rows."""
    if len(token_sequences) != len(sequence_ids):
        raise ValueError("token sequences and global sequence IDs must align")
    shifted = int(sequence_length) - 1
    selected_by_sequence: dict[int, list[int]] = defaultdict(list)
    for offset in fixed_geometry_offsets(
        source_sequences=source_sequences,
        sequence_length=sequence_length,
        sample_tokens=sample_tokens,
        seed=seed,
    ):
        sequence, position = divmod(offset, shifted)
        selected_by_sequence[sequence].append(position)
    identities: list[str] = []
    rows: list[int] = []
    flat_offset = 0
    for raw_sequence_id, tokens in zip(sequence_ids, token_sequences, strict=True):
        sequence_id = int(raw_sequence_id)
        for position in selected_by_sequence.get(sequence_id, ()):
            if position >= len(tokens) - 1:
                raise RuntimeError("geometry sample position is absent from packed D003 sequence")
            rows.append(flat_offset + position)
            identities.append(f"{sequence_id}:{position}:{int(tokens[position])}")
        flat_offset += len(tokens)
    return identities, torch.tensor(rows, dtype=torch.int64)


def expected_geometry_identity_keys(
    identities: Iterable[str],
) -> tuple[tuple[int, int, int], ...]:
    keys = tuple(identity_key(value) for value in identities)
    if len(keys) != len(set(keys)):
        raise ValueError("geometry sample identities are duplicated")
    return keys


def _as_cpu_float64(value: torch.Tensor | Any) -> torch.Tensor:
    return torch.as_tensor(value).detach().to("cpu", torch.float64)


def _as_cpu_int64(value: torch.Tensor | Any) -> torch.Tensor:
    return torch.as_tensor(value).detach().to("cpu", torch.int64)


def _finite(value: torch.Tensor, *, name: str) -> None:
    if not bool(torch.isfinite(value).all().item()):
        raise ValueError(f"{name} must be finite")


def _normalize_rows(value: torch.Tensor, *, name: str) -> torch.Tensor:
    norms = torch.linalg.vector_norm(value, dim=1)
    if bool((norms <= 0).any().item()):
        raise ValueError(f"{name} contains a zero row")
    return value / norms.unsqueeze(1)


def deterministic_pca(
    values: torch.Tensor | Any,
    *,
    project: torch.Tensor | Any | None = None,
) -> dict[str, list[list[float]] | list[float]]:
    """Mean-center only and orient each component by its first maximal loading."""
    matrix = _as_cpu_float64(values)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError("PCA requires a nonempty matrix")
    _finite(matrix, name="PCA input")
    mean = matrix.mean(dim=0)
    centered = matrix - mean
    _, _, right = torch.linalg.svd(centered, full_matrices=False)
    width = matrix.shape[1]
    components = torch.zeros((width, 2), dtype=torch.float64)
    usable = min(2, right.shape[0])
    if usable:
        components[:, :usable] = right[:usable].T
    for component in range(usable):
        loading = components[:, component]
        magnitude = loading.abs()
        maximum = magnitude.max()
        first_index = int(torch.nonzero(magnitude == maximum, as_tuple=False)[0].item())
        if float(loading[first_index].item()) < 0:
            components[:, component].neg_()
    result: dict[str, list[list[float]] | list[float]] = {
        "mean": mean.tolist(),
        "basis": components.tolist(),
        "coordinates": (centered @ components).tolist(),
    }
    if project is not None:
        projected = _as_cpu_float64(project)
        if projected.ndim != 2 or projected.shape[1] != width:
            raise ValueError("PCA projection rows do not match fitted input width")
        _finite(projected, name="PCA projection input")
        result["projected_coordinates"] = ((projected - mean) @ components).tolist()
    return result


def average_linkage(
    cosine_distance: torch.Tensor | Any,
    expert_ids: Iterable[int],
) -> dict[str, Any]:
    """Cluster without a requested count; tie-break by sorted member-ID tuples."""
    distances = _as_cpu_float64(cosine_distance)
    ids = tuple(sorted(int(value) for value in expert_ids))
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("average linkage requires unique expert IDs")
    if distances.shape != (len(ids), len(ids)):
        raise ValueError("cosine-distance matrix does not match expert IDs")
    _finite(distances, name="cosine-distance matrix")
    if not torch.allclose(distances, distances.T, rtol=0, atol=1e-10):
        raise ValueError("cosine-distance matrix must be symmetric")
    if not torch.allclose(
        distances.diagonal(), torch.zeros(len(ids), dtype=torch.float64), rtol=0, atol=1e-10
    ):
        raise ValueError("cosine-distance diagonal must be zero")
    index_by_id = {expert: index for index, expert in enumerate(ids)}
    clusters: list[tuple[int, ...]] = [(expert,) for expert in ids]
    children: dict[tuple[int, ...], tuple[tuple[int, ...], tuple[int, ...]]] = {}
    merges: list[dict[str, Any]] = []
    while len(clusters) > 1:
        candidates: list[tuple[float, tuple[int, ...], tuple[int, ...]]] = []
        for left_index, left in enumerate(clusters):
            for right in clusters[left_index + 1 :]:
                row_indices = [index_by_id[item] for item in left]
                column_indices = [index_by_id[item] for item in right]
                distance = float(distances[row_indices][:, column_indices].mean().item())
                ordered_left, ordered_right = (left, right) if left < right else (right, left)
                candidates.append((distance, ordered_left, ordered_right))
        distance, left, right = min(candidates, key=lambda item: (item[0], item[1], item[2]))
        merged = tuple(sorted((*left, *right)))
        children[merged] = (left, right)
        merges.append(
            {
                "left_members": list(left),
                "right_members": list(right),
                "members": list(merged),
                "average_cosine_distance": distance,
            }
        )
        clusters = [cluster for cluster in clusters if cluster not in {left, right}]
        clusters.append(merged)
        clusters.sort()
    root = clusters[0]

    def leaves(cluster: tuple[int, ...]) -> list[int]:
        if len(cluster) == 1:
            return [cluster[0]]
        left, right = children[cluster]
        return [*leaves(left), *leaves(right)]

    return {"merges": merges, "leaf_order": leaves(root)}


def _full_distance_from_active(
    *,
    active_ids: Sequence[int],
    active_distance: torch.Tensor,
    expert_count: int,
) -> list[list[float | None]]:
    output: list[list[float | None]] = [
        [None for _ in range(expert_count)] for _ in range(expert_count)
    ]
    for row, left in enumerate(active_ids):
        for column, right in enumerate(active_ids):
            output[int(left)][int(right)] = float(active_distance[row, column].item())
    return output


def finalize_empirical_centers(
    *,
    raw_hidden_rows: torch.Tensor | Any,
    actual_top2: torch.Tensor | Any,
    expert_count: int,
) -> dict[str, Any]:
    """Derive raw arithmetic empirical centers from sampled actual assignments."""
    hidden = _as_cpu_float64(raw_hidden_rows)
    routes = _as_cpu_int64(actual_top2)
    if hidden.ndim != 2 or routes.ndim != 2 or hidden.shape[0] != routes.shape[0]:
        raise ValueError("sampled hidden rows and Top-2 assignments must align")
    if routes.shape[1] != 2 or expert_count <= 0:
        raise ValueError("geometry requires Top-2 assignments and positive expert count")
    _finite(hidden, name="sampled raw hidden rows")
    if bool((routes < 0).any().item()) or bool((routes >= expert_count).any().item()):
        raise ValueError("sampled actual assignment is outside the expert range")
    raw_sums = torch.zeros((expert_count, hidden.shape[1]), dtype=torch.float64)
    unit_sums = torch.zeros_like(raw_sums)
    counts = torch.zeros(expert_count, dtype=torch.int64)
    unit_hidden = torch.nn.functional.normalize(hidden, dim=1)
    for slot in range(2):
        assignments = routes[:, slot]
        raw_sums.index_add_(0, assignments, hidden)
        unit_sums.index_add_(0, assignments, unit_hidden)
        counts.add_(torch.bincount(assignments, minlength=expert_count))
    active = counts > 0
    centers: list[list[float] | None] = []
    for expert in range(expert_count):
        if bool(active[expert].item()):
            centers.append((raw_sums[expert] / counts[expert]).tolist())
        else:
            centers.append(None)
    active_ids = [int(index) for index in torch.nonzero(active, as_tuple=False).flatten().tolist()]
    if active_ids:
        active_centers = torch.stack([raw_sums[index] / counts[index] for index in active_ids])
        normalized = _normalize_rows(active_centers, name="empirical centers")
        cosine_distance = 1.0 - normalized @ normalized.T
        cosine_distance.fill_diagonal_(0)
        linkage = average_linkage(cosine_distance, active_ids)
        empirical_order = [*linkage["leaf_order"], *[index for index in range(expert_count) if not bool(active[index].item())]]
    else:
        active_centers = torch.empty((0, hidden.shape[1]), dtype=torch.float64)
        cosine_distance = torch.empty((0, 0), dtype=torch.float64)
        linkage = {"merges": [], "leaf_order": []}
        empirical_order = list(range(expert_count))
    pca = deterministic_pca(hidden, project=active_centers if active_ids else None)
    center_coordinates: list[list[float] | None] = [None for _ in range(expert_count)]
    for expert, coordinate in zip(active_ids, pca.pop("projected_coordinates", []), strict=True):
        center_coordinates[expert] = coordinate
    return {
        "sample_token_count": int(hidden.shape[0]),
        "top_k": 2,
        "assignment_counts": counts.tolist(),
        "raw_sum_per_expert": raw_sums.tolist(),
        "unit_normalized_sum_per_expert": unit_sums.tolist(),
        "empirical_centers": centers,
        "active_expert_ids": active_ids,
        "zero_count_expert_ids": [index for index in range(expert_count) if not bool(active[index].item())],
        "empirical_center_order": empirical_order,
        "empirical_center_cosine_distance": _full_distance_from_active(
            active_ids=active_ids,
            active_distance=cosine_distance,
            expert_count=expert_count,
        ),
        "empirical_center_average_linkage": linkage,
        "raw_hidden_pca": pca,
        "empirical_center_pca_coordinates": center_coordinates,
    }


def category_enrichment(
    category_counts: Mapping[str, torch.Tensor | Sequence[int] | Any],
    *,
    expert_count: int,
) -> dict[str, Any]:
    """Return signed category share minus global expert share without pseudocounts."""
    if expert_count <= 0:
        raise ValueError("expert count must be positive")
    if not category_counts:
        raise ValueError("category table must be nonempty")
    counts_by_category = {
        str(category): _as_cpu_int64(counts) for category, counts in sorted(category_counts.items())
    }
    if any(values.shape != (expert_count,) for values in counts_by_category.values()):
        raise ValueError("category assignment count shape is invalid")
    total = torch.stack(list(counts_by_category.values())).sum(dim=0)
    denominator = int(total.sum().item())
    if denominator <= 0:
        raise ValueError("category assignment denominator is empty")
    global_share = total.to(torch.float64) / denominator
    enrichment: dict[str, list[float]] = {}
    for category, counts in counts_by_category.items():
        category_total = int(counts.sum().item())
        if category_total <= 0:
            raise ValueError("category assignment count is empty")
        enrichment[category] = (counts.to(torch.float64) / category_total - global_share).tolist()
    return {
        "categories": list(counts_by_category),
        "counts": {category: counts.tolist() for category, counts in counts_by_category.items()},
        "global_assignment_counts": total.tolist(),
        "global_assignment_share": global_share.tolist(),
        "signed_probability_enrichment": enrichment,
        "assignment_count": denominator,
        "pseudocount": None,
    }


def shuffled_category_counts(
    *,
    identities: Sequence[str],
    categories: Sequence[str],
    actual_top2: torch.Tensor | Any,
    expert_count: int,
    seed: int = CATEGORY_SHUFFLE_SEED,
) -> dict[str, torch.Tensor]:
    """Permute labels over canonical rows while preserving each row's Top-2."""
    if len(identities) != len(categories):
        raise ValueError("population identities and categories must align")
    routes = _as_cpu_int64(actual_top2)
    if routes.ndim != 2 or routes.shape != (len(identities), 2):
        raise ValueError("population assignments must be [token, Top-2]")
    order = sorted(range(len(identities)), key=lambda index: identity_key(identities[index]))
    ordered_categories = [str(categories[index]) for index in order]
    shuffled = list(ordered_categories)
    random.Random(int(seed)).shuffle(shuffled)
    counts: dict[str, torch.Tensor] = {}
    for source_index, category in zip(order, shuffled, strict=True):
        table = counts.setdefault(category, torch.zeros(expert_count, dtype=torch.int64))
        table.add_(torch.bincount(routes[source_index], minlength=expert_count))
    return counts


def router_row_geometry(
    router_weight: torch.Tensor | Any,
    *,
    expert_ids: Iterable[int] | None = None,
) -> dict[str, Any]:
    """Analyze only learned linear router rows; no centroid input is accepted."""
    rows = _as_cpu_float64(router_weight)
    if rows.ndim != 2 or rows.shape[0] == 0 or rows.shape[1] == 0:
        raise ValueError("router rows must be a nonempty expert-by-hidden matrix")
    _finite(rows, name="router rows")
    ids = tuple(range(rows.shape[0])) if expert_ids is None else tuple(int(item) for item in expert_ids)
    if len(ids) != rows.shape[0] or len(set(ids)) != len(ids):
        raise ValueError("router expert IDs do not match row count")
    normalized = _normalize_rows(rows, name="router rows")
    cosine_similarity = normalized @ normalized.T
    cosine_distance = 1.0 - cosine_similarity
    cosine_distance.fill_diagonal_(0)
    linkage = average_linkage(cosine_distance, ids)
    return {
        "status": "APPLICABLE",
        "source": "module.moe.router.weight",
        "expert_ids": list(ids),
        "rows": rows.tolist(),
        "row_norms": torch.linalg.vector_norm(rows, dim=1).tolist(),
        "row_cosine_distance": cosine_distance.tolist(),
        "row_average_linkage": linkage,
        "row_pca": deterministic_pca(rows),
    }


def router_row_not_applicable(*, selector_owner: str) -> dict[str, str]:
    if not str(selector_owner).strip():
        raise ValueError("NOT_APPLICABLE router record requires selector owner")
    return {
        "status": "NOT_APPLICABLE",
        "selector_owner": str(selector_owner),
        "reason": "actual selector has no learned linear router rows",
    }


@dataclass
class _LayerLocal:
    sampled_identities: list[str]
    sampled_categories: list[str]
    sampled_hidden_rows: list[torch.Tensor]
    sampled_top2: list[torch.Tensor]
    population_identities: list[str]
    population_categories: list[str]
    population_top2: list[torch.Tensor]


class GeometryAccumulator:
    """Rank-local actual-dispatch recorder for one compact geometry artifact."""

    def __init__(
        self,
        *,
        num_experts: int,
        expected_sample_identities: Iterable[str],
    ) -> None:
        if num_experts <= 0:
            raise ValueError("geometry accumulator requires a positive expert count")
        expected = tuple(str(value) for value in expected_sample_identities)
        keys = expected_geometry_identity_keys(expected)
        if len(expected) != GEOMETRY_SAMPLE_TOKENS:
            raise ValueError("geometry accumulator requires exactly 8192 expected identities")
        self.num_experts = int(num_experts)
        self.expected_sample_identities = expected
        self._expected_set = set(expected)
        self._layers: dict[int, _LayerLocal] = {}

    def update(
        self,
        *,
        layer: int,
        router_inputs: torch.Tensor,
        actual_top2: torch.Tensor,
        token_identities: Sequence[str],
        categories: Sequence[str],
        sample_identities: Sequence[str],
        sample_rows: torch.Tensor,
    ) -> None:
        hidden = _as_cpu_float64(router_inputs)
        routes = _as_cpu_int64(actual_top2)
        rows = _as_cpu_int64(sample_rows).flatten()
        identities = [str(item) for item in token_identities]
        labels = [str(item) for item in categories]
        required = [str(item) for item in sample_identities]
        if hidden.ndim != 2 or routes.shape != (hidden.shape[0], 2):
            raise ValueError("actual dispatch and router inputs must align as [token, Top-2]")
        if len(identities) != hidden.shape[0] or len(labels) != hidden.shape[0]:
            raise ValueError("D003 provenance does not align with actual dispatch")
        if len(identities) != len(set(identities)):
            raise ValueError("D003 token identities must be unique per dispatch")
        if len(required) != len(rows) or len(required) != len(set(required)):
            raise ValueError("required sample rows and identities must be one-to-one")
        if bool((rows < 0).any().item()) or bool((rows >= hidden.shape[0]).any().item()):
            raise ValueError("sample row is outside actual dispatch")
        observed = [identities[int(row)] for row in rows.tolist()]
        if observed != required:
            raise ValueError("sample identities differ from actual dispatch provenance")
        if not set(required).issubset(self._expected_set):
            raise ValueError("local sample identity is outside canonical geometry sample")
        if bool((routes < 0).any().item()) or bool((routes >= self.num_experts).any().item()):
            raise ValueError("actual Top-2 assignment is outside expert range")
        target = self._layers.setdefault(
            int(layer),
            _LayerLocal([], [], [], [], [], [], []),
        )
        if target.population_identities:
            raise ValueError("one geometry population dispatch per layer is required")
        target.population_identities = identities
        target.population_categories = labels
        target.population_top2 = [routes]
        target.sampled_identities = required
        target.sampled_categories = [labels[int(row)] for row in rows.tolist()]
        target.sampled_hidden_rows = [hidden.index_select(0, rows)]
        target.sampled_top2 = [routes.index_select(0, rows)]

    def finalize(self) -> dict[str, Any]:
        layers: dict[str, Any] = {}
        for layer, local in sorted(self._layers.items()):
            sampled_hidden = torch.cat(local.sampled_hidden_rows, dim=0)
            sampled_top2 = torch.cat(local.sampled_top2, dim=0)
            population_top2 = torch.cat(local.population_top2, dim=0)
            layers[str(layer)] = {
                "sample_identities": list(local.sampled_identities),
                "sample_categories": list(local.sampled_categories),
                "sample_hidden_rows": sampled_hidden,
                "sample_actual_top2": sampled_top2,
                "population_identities": list(local.population_identities),
                "population_categories": list(local.population_categories),
                "population_actual_top2": population_top2,
                "population_assignment_counts": torch.bincount(
                    population_top2.flatten(), minlength=self.num_experts
                ),
                "population_token_count": int(population_top2.shape[0]),
                "top_k": int(population_top2.shape[1]),
            }
        return {
            "schema_version": GEOMETRY_SCHEMA_VERSION,
            "num_experts": self.num_experts,
            "expected_sample_identities": list(self.expected_sample_identities),
            "layers": layers,
        }


def _merge_tensor_records(records: Sequence[Mapping[str, Any]], field: str) -> torch.Tensor:
    values = [torch.as_tensor(record[field]) for record in records]
    if not values:
        raise ValueError(f"no records supplied for {field}")
    return torch.cat(values, dim=0)


def merge_rank_geometry(
    rank_artifacts: Iterable[Mapping[str, Any]],
    *,
    expected_layers: Iterable[int | str],
) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """Merge rank-local geometry records in canonical token order.

    The returned JSON-safe artifact omits raw sample tensors. The companion
    tensor mapping is the exact raw sampled hidden-state record to persist in a
    compact torch artifact.
    """
    artifacts = list(rank_artifacts)
    if not artifacts:
        raise ValueError("rank geometry artifacts are required")
    expert_counts = {int(record["num_experts"]) for record in artifacts}
    if len(expert_counts) != 1:
        raise ValueError("expert count differs across rank geometry artifacts")
    num_experts = expert_counts.pop()
    expected_ids = tuple(str(value) for value in artifacts[0]["expected_sample_identities"])
    if any(tuple(map(str, record["expected_sample_identities"])) != expected_ids for record in artifacts):
        raise ValueError("expected geometry sample differs across ranks")
    if len(expected_ids) != GEOMETRY_SAMPLE_TOKENS:
        raise ValueError("canonical geometry sample count is not 8192")
    expected_keys = expected_geometry_identity_keys(expected_ids)
    required_layers = {str(int(layer)) for layer in expected_layers}
    observed_layers = {
        layer for artifact in artifacts for layer in artifact["layers"]
    }
    if observed_layers != required_layers:
        raise ValueError(
            f"geometry layer coverage mismatch missing={sorted(required_layers - observed_layers, key=int)} "
            f"unexpected={sorted(observed_layers - required_layers, key=int)}"
        )
    artifact: dict[str, Any] = {
        "schema_version": GEOMETRY_SCHEMA_VERSION,
        "kind": GEOMETRY_KIND,
        "num_experts": num_experts,
        "geometry_sample": {
            "seed": GEOMETRY_SAMPLE_SEED,
            "sample_tokens": GEOMETRY_SAMPLE_TOKENS,
            "probe_tokens": GEOMETRY_PROBE_TOKENS,
            "source_sequences": GEOMETRY_SOURCE_SEQUENCES,
            "sample_identities": list(expected_ids),
            "raw_hidden_state_storage": "geometry-samples.pt",
        },
        "layers": {},
    }
    raw_payload: dict[str, torch.Tensor] = {}
    for layer in sorted(required_layers, key=int):
        records = [item["layers"][layer] for item in artifacts if layer in item["layers"]]
        if len(records) != len(artifacts):
            raise ValueError(f"geometry layer {layer} is absent on one or more ranks")
        sample_identities = [identity for record in records for identity in record["sample_identities"]]
        if len(sample_identities) != len(set(sample_identities)):
            raise ValueError(f"geometry sample identities are duplicated for layer {layer}")
        if set(sample_identities) != set(expected_ids):
            raise ValueError(f"geometry sample identities are incomplete for layer {layer}")
        sample_order = sorted(range(len(sample_identities)), key=lambda index: identity_key(sample_identities[index]))
        if [sample_identities[index] for index in sample_order] != list(expected_ids):
            raise ValueError(f"geometry sample order differs from canonical order for layer {layer}")
        sample_hidden = _merge_tensor_records(records, "sample_hidden_rows").index_select(
            0, torch.tensor(sample_order, dtype=torch.long)
        )
        sample_top2 = _merge_tensor_records(records, "sample_actual_top2").index_select(
            0, torch.tensor(sample_order, dtype=torch.long)
        )
        sample_categories = [
            category
            for record in records
            for category in record["sample_categories"]
        ]
        sample_categories = [sample_categories[index] for index in sample_order]
        if sample_hidden.shape[0] != GEOMETRY_SAMPLE_TOKENS or sample_top2.shape != (
            GEOMETRY_SAMPLE_TOKENS,
            2,
        ):
            raise ValueError(f"geometry sample shape is invalid for layer {layer}")
        population_identities = [
            identity
            for record in records
            for identity in record["population_identities"]
        ]
        population_categories = [
            category
            for record in records
            for category in record["population_categories"]
        ]
        population_top2 = _merge_tensor_records(records, "population_actual_top2")
        population_order = sorted(
            range(len(population_identities)), key=lambda index: identity_key(population_identities[index])
        )
        if len(population_identities) != len(set(population_identities)):
            raise ValueError(f"population identities are duplicated for layer {layer}")
        population_identities = [population_identities[index] for index in population_order]
        population_categories = [population_categories[index] for index in population_order]
        population_top2 = population_top2.index_select(
            0, torch.tensor(population_order, dtype=torch.long)
        )
        if population_top2.shape != (len(population_identities), 2):
            raise ValueError(f"population Top-2 shape is invalid for layer {layer}")
        population_counts: dict[str, torch.Tensor] = {}
        for category, routes in zip(population_categories, population_top2, strict=True):
            population_counts.setdefault(
                str(category), torch.zeros(num_experts, dtype=torch.int64)
            ).add_(torch.bincount(routes, minlength=num_experts))
        full_assignment_counts = torch.bincount(
            population_top2.flatten(), minlength=num_experts
        )
        if int(full_assignment_counts.sum().item()) != len(population_identities) * 2:
            raise ValueError(f"actual assignment conservation failed for layer {layer}")
        shuffled = shuffled_category_counts(
            identities=population_identities,
            categories=population_categories,
            actual_top2=population_top2,
            expert_count=num_experts,
        )
        centers = finalize_empirical_centers(
            raw_hidden_rows=sample_hidden,
            actual_top2=sample_top2,
            expert_count=num_experts,
        )
        raw_payload[layer] = sample_hidden.to(torch.bfloat16)
        artifact["layers"][layer] = {
            "sample": {
                "identities": list(expected_ids),
                "categories": sample_categories,
                "actual_top2": sample_top2.tolist(),
                "raw_hidden_file_key": layer,
            },
            "empirical_centers": centers,
            "category_to_expert": {
                "actual": category_enrichment(population_counts, expert_count=num_experts),
                "shuffled_labels_seed_20260814": category_enrichment(
                    shuffled, expert_count=num_experts
                ),
            },
            "population": {
                "actual_dispatch_token_count": len(population_identities),
                "top_k": 2,
                "actual_assignment_counts": full_assignment_counts.tolist(),
                "assignment_conserved": True,
                "category_assignment_conserved": all(
                    torch.equal(
                        torch.stack(list(population_counts.values())).sum(dim=0),
                        full_assignment_counts,
                    )
                    for _ in [None]
                ),
            },
        }
    validate_geometry_artifact(artifact, expected_layers=required_layers)
    return artifact, raw_payload


def attach_router_row_geometry(
    artifact: dict[str, Any],
    *,
    records_per_layer: Mapping[str, Mapping[str, Any]],
) -> None:
    for layer in artifact["layers"]:
        record = records_per_layer.get(layer)
        if record is None:
            raise ValueError(f"router-row record is missing for layer {layer}")
        artifact["layers"][layer]["router_rows"] = dict(record)
    validate_geometry_artifact(artifact, expected_layers=artifact["layers"])


def validate_geometry_artifact(
    artifact: Mapping[str, Any],
    *,
    expected_layers: Iterable[int | str],
) -> None:
    if int(artifact.get("schema_version", -1)) != GEOMETRY_SCHEMA_VERSION:
        raise ValueError("geometry artifact has unsupported schema")
    layers = artifact.get("layers")
    expected = {str(int(layer)) for layer in expected_layers}
    if not isinstance(layers, Mapping) or set(layers) != expected:
        raise ValueError("geometry artifact layer coverage is incomplete")
    sample = artifact.get("geometry_sample", {})
    if int(sample.get("sample_tokens", 0)) != GEOMETRY_SAMPLE_TOKENS:
        raise ValueError("geometry artifact sample count is not 8192")
    if int(sample.get("probe_tokens", 0)) != GEOMETRY_PROBE_TOKENS:
        raise ValueError("geometry artifact probe count is not 1024")
    identities = list(map(str, sample.get("sample_identities", ())))
    if len(identities) != GEOMETRY_SAMPLE_TOKENS or len(identities) != len(set(identities)):
        raise ValueError("geometry artifact canonical identities are invalid")
    expected_geometry_identity_keys(identities)
    forbidden = set()

    def visit(value: Any) -> None:
        if isinstance(value, Mapping):
            forbidden.update(set(value).intersection(EXCLUDED_LEGACY_KEYS))
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    visit(artifact)
    if forbidden:
        raise ValueError(f"geometry artifact contains excluded legacy keys: {sorted(forbidden)}")
    for layer, record in layers.items():
        population = record.get("population", {})
        if not bool(population.get("assignment_conserved", False)) or not bool(
            population.get("category_assignment_conserved", False)
        ):
            raise ValueError(f"geometry conservation failed for layer {layer}")
        centers = record.get("empirical_centers", {})
        if len(centers.get("assignment_counts", ())) != int(artifact["num_experts"]):
            raise ValueError(f"geometry center count shape is invalid for layer {layer}")
        zero = set(map(int, centers.get("zero_count_expert_ids", ())))
        raw_centers = centers.get("empirical_centers", ())
        if any(raw_centers[index] is not None for index in zero):
            raise ValueError(f"zero-count geometry center is not NOT_APPLICABLE for layer {layer}")
        outputs = record.get("expert_output_similarity")
        if outputs is not None and int(outputs.get("sample_token_count", 0)) != GEOMETRY_PROBE_TOKENS:
            raise ValueError(f"output probe count is invalid for layer {layer}")
