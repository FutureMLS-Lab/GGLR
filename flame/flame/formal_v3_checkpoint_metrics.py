"""Paper-only statistics from frozen-checkpoint actual expert assignments."""

from __future__ import annotations

import json
import math
import os
import random
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping

import torch


def _as_counts(counts: torch.Tensor) -> torch.Tensor:
    result = torch.as_tensor(counts, dtype=torch.float64).flatten()
    if result.numel() == 0 or torch.any(result < 0) or not torch.isfinite(result).all():
        raise ValueError("expert counts must be finite nonnegative values")
    return result


def finalize_expert_load(counts: torch.Tensor) -> dict[str, float]:
    """Paper load statistics from globally summed actual assignment counts."""
    values = _as_counts(counts)
    mean = values.mean()
    probabilities = values / values.sum()
    positive = probabilities[probabilities > 0]
    entropy = float(-(positive * positive.log()).sum().item())
    return {
        "maxvio": float(((values.max() - mean) / mean).item()),
        "mard": float(((values - mean).abs().mean() / mean).item()),
        "normalized_entropy": entropy / math.log(values.numel()),
    }


def _window_load_summary(
    window_counts: Iterable[torch.Tensor],
) -> dict[str, float | int | None]:
    """Paper p95 over complete, nonoverlapping 65,536-token windows."""
    metrics = [finalize_expert_load(counts) for counts in window_counts]
    return {
        "complete_window_count": len(metrics),
        **{
            field + "_p95": (
                float(torch.quantile(
                    torch.tensor([item[field] for item in metrics], dtype=torch.float64),
                    0.95, interpolation="linear",
                ))
                if metrics else None
            )
            for field in ("mard", "maxvio")
        },
    }


def _entropy(probabilities: torch.Tensor) -> float:
    positive = probabilities[probabilities > 0]
    return float(-(positive * positive.log()).sum().item())


def finalize_category_routing(
    category_counts: Mapping[str, Iterable[int]],
) -> dict[str, Any]:
    """Source-category MI and NMI from globally merged assignment mass."""
    categories = sorted(category_counts)
    joint = torch.stack([
        torch.as_tensor(category_counts[key], dtype=torch.float64)
        for key in categories
    ])
    total = joint.sum()
    category_probabilities = joint.sum(dim=1) / total
    expert_probabilities = joint.sum(dim=0) / total
    probabilities = joint / total
    expected = category_probabilities[:, None] * expert_probabilities[None, :]
    positive = probabilities > 0
    mutual_information = float(
        (probabilities[positive] * (probabilities[positive] / expected[positive]).log()).sum()
    )
    normalization = math.sqrt(_entropy(category_probabilities) * _entropy(expert_probabilities))
    return {
        "normalized_mutual_information": (
            mutual_information / normalization if normalization > 0 else None
        ),
    }


@dataclass(frozen=True)
class DispatchObservation:
    layer: int | None
    token_indices: Any
    expert_indices: Any
    router_inputs: Any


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


class FrozenValidationMetricAccumulator:
    """Actual-dispatch counts needed by paper load, window p95, and source NMI."""

    def __init__(self, *, num_experts: int) -> None:
        self.num_experts = int(num_experts)
        self.expert_counts: dict[str, torch.Tensor] = {}
        self.document_counts: dict[str, dict[str, torch.Tensor]] = {}
        self.document_categories: dict[str, str] = {}
        self.sequence_counts: dict[str, dict[int, torch.Tensor]] = {}
        self.sequence_token_counts: dict[str, dict[int, int]] = {}

    def update(
        self, *, layer: int, actual_indices: torch.Tensor,
        categories: Iterable[str], document_ids: Iterable[str],
        sequence_ids: Iterable[int],
    ) -> None:
        key = str(layer)
        routes = actual_indices.detach().to("cpu", torch.int64)
        categories = list(map(str, categories))
        documents = list(map(str, document_ids))
        self.document_categories.update(zip(documents, categories))
        counts = torch.bincount(routes.flatten(), minlength=self.num_experts)
        self.expert_counts.setdefault(key, torch.zeros_like(counts)).add_(counts)
        for labels, owner, token_owner in (
            (documents, self.document_counts.setdefault(key, {}), None),
            (sequence_ids, self.sequence_counts.setdefault(key, {}),
             self.sequence_token_counts.setdefault(key, {})),
        ):
            names, grouped, tokens = _grouped_expert_counts(
                labels, routes, num_experts=self.num_experts
            )
            for name, value, token_count in zip(names, grouped, tokens):
                owner.setdefault(name, torch.zeros_like(value)).add_(value)
                if token_owner is not None:
                    token_owner[name] = token_owner.get(name, 0) + int(token_count)

    def finalize(self) -> dict[str, Any]:
        return {
            "num_experts": self.num_experts,
            "expert_counts_per_layer": self.expert_counts,
            "document_counts_per_layer": self.document_counts,
            "document_categories": self.document_categories,
            "sequence_counts_per_layer": self.sequence_counts,
            "sequence_token_counts_per_layer": self.sequence_token_counts,
        }


def _fixed_seed_shuffled_document_categories(
    document_categories: Mapping[str, str],
) -> tuple[list[str], list[str]]:
    documents = sorted(map(str, document_categories))
    shuffled_categories = [str(document_categories[document]) for document in documents]
    random.Random(20260814).shuffle(shuffled_categories)
    return documents, shuffled_categories


def merge_rank_artifacts(
    artifacts: Iterable[Mapping[str, Any]], *, window_tokens: Iterable[int],
) -> dict[str, Any]:
    """Sum actual counts globally before deriving paper statistics."""
    artifacts = list(artifacts)
    expert_count = int(artifacts[0]["num_experts"])
    layers = sorted(artifacts[0]["expert_counts_per_layer"], key=int)
    result: dict[str, Any] = {
        "num_experts": expert_count,
        "expert_counts_per_layer": {},
        "load_metrics_per_layer": {},
        "window_load_metrics_per_layer": {},
        "category_metrics_per_layer": {},
    }
    document_categories = {}
    for artifact in artifacts:
        document_categories.update(artifact["document_categories"])
    documents, shuffled_categories = _fixed_seed_shuffled_document_categories(document_categories)
    shuffled = dict(zip(documents, shuffled_categories))
    for layer in layers:
        counts = torch.stack([
            torch.as_tensor(artifact["expert_counts_per_layer"][layer], dtype=torch.int64)
            for artifact in artifacts
        ]).sum(dim=0)
        result["expert_counts_per_layer"][layer] = counts.tolist()
        result["load_metrics_per_layer"][layer] = finalize_expert_load(counts)
        document_counts: dict[str, torch.Tensor] = {}
        sequence_counts: dict[int, torch.Tensor] = {}
        sequence_tokens: dict[int, int] = {}
        for artifact in artifacts:
            for document, values in artifact["document_counts_per_layer"][layer].items():
                value = torch.as_tensor(values, dtype=torch.int64)
                document_counts.setdefault(document, torch.zeros_like(value)).add_(value)
            for sequence, values in artifact["sequence_counts_per_layer"][layer].items():
                value = torch.as_tensor(values, dtype=torch.int64)
                sequence_counts.setdefault(int(sequence), torch.zeros_like(value)).add_(value)
            for sequence, token_count in artifact["sequence_token_counts_per_layer"][layer].items():
                key = int(sequence)
                sequence_tokens[key] = sequence_tokens.get(key, 0) + int(token_count)
        kinds = {
            "token_balanced": {},
            "document_balanced": {},
            "shuffled_token_balanced_seed_20260814": {},
            "shuffled_document_balanced_seed_20260814": {},
        }
        for document, values in sorted(document_counts.items()):
            for name, category, mass in (
                ("token_balanced", document_categories[document], values.double()),
                ("document_balanced", document_categories[document], values.double() / values.sum()),
                ("shuffled_token_balanced_seed_20260814", shuffled[document], values.double()),
                ("shuffled_document_balanced_seed_20260814", shuffled[document], values.double() / values.sum()),
            ):
                kinds[name].setdefault(category, torch.zeros(expert_count, dtype=torch.float64)).add_(mass)
        result["category_metrics_per_layer"][layer] = {
            name: finalize_category_routing(joint) for name, joint in kinds.items()
        }
        for window_size in window_tokens:
            completed = []
            pending = torch.zeros(expert_count, dtype=torch.int64)
            token_count = 0
            for sequence in sorted(sequence_counts):
                pending += sequence_counts[sequence]
                token_count += sequence_tokens[sequence]
                if token_count == int(window_size):
                    completed.append(pending.clone())
                    pending.zero_()
                    token_count = 0
            result["window_load_metrics_per_layer"][layer] = _window_load_summary(completed)
    load = result["load_metrics_per_layer"]
    windows = result["window_load_metrics_per_layer"]
    result["paper_summary"] = {
        field + "_mean": sum(load[layer][field] for layer in layers) / len(layers)
        for field in ("mard", "maxvio", "normalized_entropy")
    }
    for field in ("mard", "maxvio"):
        worst_layer = max(layers, key=lambda layer: load[layer][field])
        result["paper_summary"]["worst_layer_" + field] = load[worst_layer][field]
        result["paper_summary"]["worst_layer_" + field + "_layer"] = int(worst_layer)
        p95 = [windows[layer][field + "_p95"] for layer in layers]
        result["paper_summary"][field + "_p95_mean"] = (
            sum(p95) / len(layers) if all(value is not None for value in p95) else None
        )
    for kind in kinds:
        values = [
            result["category_metrics_per_layer"][layer][kind]["normalized_mutual_information"]
            for layer in layers
        ]
        result["paper_summary"][kind + "_nmi_mean"] = (
            sum(values) / len(layers) if all(value is not None for value in values) else None
        )
    return result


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
    owner: Any, *, attribute: str,
    layer_getter: Callable[[], int | None],
    on_observation: Callable[[DispatchObservation], None],
) -> Iterator[None]:
    """Observe the selected real expert dispatch without changing its result."""
    original = getattr(owner, attribute)

    @wraps(original)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        result = original(*args, **kwargs)
        on_observation(DispatchObservation(
            layer=layer_getter(),
            token_indices=kwargs.get("token_indices"),
            expert_indices=kwargs["expert_indices"],
            router_inputs=kwargs["x"],
        ))
        return result

    setattr(owner, attribute, wrapper)
    try:
        yield
    finally:
        setattr(owner, attribute, original)


def serialize_numeric_artifact(artifact: Mapping[str, Any]) -> dict[str, Any]:
    """Keep the existing metric-name/data interface for paper consumers."""
    records: list[dict[str, Any]] = []

    def visit(path: str, value: Any) -> None:
        if isinstance(value, Mapping):
            for key, child in value.items():
                visit(path + "/" + str(key) if path else str(key), child)
        elif isinstance(value, (int, float, list)) and not isinstance(value, bool):
            records.append({"metric_name": path, "data": value})

    visit("", artifact)
    return {"schema_version": 1, "numeric_records": records}
