"""Paper raw-input empirical geometry and deterministic sample positions."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
import random
from typing import Any

import torch

GEOMETRY_SAMPLE_SEED = 20260814
GEOMETRY_SAMPLE_TOKENS = 8192
GEOMETRY_SOURCE_SEQUENCES = 3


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


def _as_cpu_float64(value: torch.Tensor | Any) -> torch.Tensor:
    return torch.as_tensor(value).detach().to("cpu", torch.float64)


def _as_cpu_int64(value: torch.Tensor | Any) -> torch.Tensor:
    return torch.as_tensor(value).detach().to("cpu", torch.int64)


def finalize_empirical_centers(
    *, raw_hidden_rows: torch.Tensor | Any,
    actual_top2: torch.Tensor | Any, expert_count: int,
) -> dict[str, Any]:
    """Paper empirical means use both actual assignments of each raw input."""
    hidden = _as_cpu_float64(raw_hidden_rows)
    routes = _as_cpu_int64(actual_top2)
    sums = torch.zeros((expert_count, hidden.shape[1]), dtype=torch.float64)
    counts = torch.zeros(expert_count, dtype=torch.int64)
    for slot in range(routes.shape[1]):
        assignments = routes[:, slot]
        sums.index_add_(0, assignments, hidden)
        counts.add_(torch.bincount(assignments, minlength=expert_count))
    active = counts > 0
    active_ids = active.nonzero().flatten().tolist()
    means = sums[active] / counts[active, None]
    unit_means = means / torch.linalg.vector_norm(means, dim=1, keepdim=True)
    distance = 1.0 - unit_means @ unit_means.T
    distance.fill_diagonal_(0)
    pair_mask = torch.triu(torch.ones_like(distance, dtype=torch.bool), diagonal=1)
    overall = hidden.mean(dim=0)
    between = (counts[active, None] * (means - overall).square()).sum()
    total = routes.shape[1] * (hidden - overall).square().sum()
    centers: list[Any] = [None] * expert_count
    distances: list[Any] = [[None] * expert_count for _ in range(expert_count)]
    for row, expert in enumerate(active_ids):
        centers[expert] = means[row].tolist()
        for column, other in enumerate(active_ids):
            distances[expert][other] = float(distance[row, column])
    return {
        "sample_token_count": hidden.shape[0],
        "assignment_counts": counts.tolist(),
        "active_expert_ids": active_ids,
        "empirical_centers": centers,
        "empirical_center_cosine_distance": distances,
        "mean_separation": float(distance[pair_mask].mean()) if len(active_ids) > 1 else None,
        "explained_fraction": float(between / total) if total > 0 else None,
    }


def router_row_geometry(router_weight: torch.Tensor | Any) -> dict[str, Any]:
    """Endpoint cosine of learned router rows, excluding self-pairs."""
    rows = _as_cpu_float64(router_weight)
    normalized = rows / torch.linalg.vector_norm(rows, dim=1, keepdim=True)
    cosine = normalized @ normalized.T
    pair_mask = torch.triu(torch.ones_like(cosine, dtype=torch.bool), diagonal=1)
    distance = 1.0 - cosine
    distance.fill_diagonal_(0)
    return {
        "status": "APPLICABLE",
        "source": "module.moe.router.weight",
        "expert_ids": list(range(rows.shape[0])),
        "row_cosine_distance": distance.tolist(),
        "mean_pairwise_cosine": float(cosine[pair_mask].mean()),
    }
