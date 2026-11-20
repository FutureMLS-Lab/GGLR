#!/usr/bin/env python3
"""Compute cluster-validity tables from one Validation run."""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
import torch


METRIC_KEYS = (
    "davies_bouldin",
    "calinski_harabasz",
    "silhouette",
    "dunn",
    "xie_beni",
    "explained_variance",
)


def cluster_metrics(hidden: torch.Tensor, top2: list[list[int]], configured_experts: int) -> dict[str, float | int]:
    torch.set_num_threads(1)
    values = hidden.float().numpy().astype(np.float64, copy=False)
    routes = np.asarray(top2, dtype=np.int64)
    token_count = values.shape[0]
    full_membership = np.zeros((token_count, configured_experts), dtype=np.float64)
    np.add.at(full_membership, (np.arange(token_count)[:, None], routes), 1.0)
    active = np.flatnonzero(full_membership.sum(axis=0) > 0)
    membership = full_membership[:, active]
    counts = membership.sum(axis=0)
    remap = np.full(configured_experts, -1, dtype=np.int64)
    remap[active] = np.arange(active.size)
    labels = remap[routes]
    active_count = int(active.size)
    assignment_count = 2 * token_count

    centers = (membership.T @ values) / counts[:, None]
    point_center_sq = cdist(values, centers, metric="sqeuclidean")
    assigned_sq = point_center_sq[np.arange(token_count)[:, None], labels]
    within_ss = float(assigned_sq.sum())
    overall = values.mean(axis=0)
    between_ss = float((counts[:, None] * (centers - overall) ** 2).sum())
    explained_variance = between_ss / (within_ss + between_ss)
    calinski_harabasz = (between_ss / (active_count - 1)) / (
        within_ss / (assignment_count - active_count)
    )

    center_distances = cdist(centers, centers, metric="euclidean")
    center_distances_no_diagonal = center_distances.copy()
    np.fill_diagonal(center_distances_no_diagonal, np.inf)
    scatter = (membership * np.sqrt(point_center_sq)).sum(axis=0) / counts
    davies_bouldin = float(
        np.max(
            (scatter[:, None] + scatter[None, :]) / center_distances_no_diagonal,
            axis=1,
        ).mean()
    )
    minimum_center_sq = float(np.min(center_distances_no_diagonal) ** 2)
    xie_beni = float("inf") if minimum_center_sq == 0.0 else within_ss / (assignment_count * minimum_center_sq)

    silhouette_sum = 0.0
    silhouette_count = 0
    for start in range(0, token_count, 256):
        stop = min(start + 256, token_count)
        distance_sums = cdist(values[start:stop], values, metric="euclidean") @ membership
        block_labels = labels[start:stop]
        own = np.take_along_axis(distance_sums, block_labels, axis=1) / (
            counts[block_labels] - 1.0
        )
        candidates = np.broadcast_to(
            (distance_sums / counts)[:, None, :],
            (stop - start, 2, active_count),
        ).copy()
        candidates[
            np.arange(stop - start)[:, None], np.arange(2)[None, :], block_labels
        ] = np.inf
        nearest = candidates.min(axis=2)
        silhouette = (nearest - own) / np.maximum(own, nearest)
        silhouette_sum += float(silhouette.sum())
        silhouette_count += int(silhouette.size)

    return {
        "active_experts": active_count,
        "davies_bouldin": davies_bouldin,
        "calinski_harabasz": float(calinski_harabasz),
        "silhouette": silhouette_sum / silhouette_count,
        "dunn": 0.0,
        "xie_beni": float(xie_beni),
        "explained_variance": float(explained_variance),
    }


def write_cluster_outputs(
    run_dir: Path, raw: dict[str, torch.Tensor], geometry: dict
) -> dict[str, dict[str, float]]:
    output_dir = run_dir / "analysis"
    output_dir.mkdir(parents=True, exist_ok=True)
    layers = sorted(raw, key=int)
    inputs = [
        (
            raw[layer],
            geometry["layers"][layer]["sample"]["actual_top2"],
            int(geometry["num_experts"]),
        )
        for layer in layers
    ]
    with futures.ProcessPoolExecutor(max_workers=len(layers)) as pool:
        calculated = pool.map(cluster_metrics, *zip(*inputs, strict=True))
        rows = [
            {"layer": int(layer), **row}
            for layer, row in zip(layers, calculated, strict=True)
        ]

    summary = {
        key: {
            "mean": float(np.mean([row[key] for row in rows])),
            "std": float(np.std([row[key] for row in rows])),
        }
        for key in METRIC_KEYS
    }
    (output_dir / "cluster_validity_summary.json").write_text(
        json.dumps({"method": geometry["method"], "layers": rows, "summary": summary}, indent=2)
        + "\n",
        encoding="utf-8",
    )
    with (output_dir / "cluster_validity_per_layer.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=["layer", "active_experts", *METRIC_KEYS])
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Cluster-validity metrics",
        "",
        f"Method: `{geometry['method']}`",
        "",
        "| Metric | Mean across layers | Standard deviation | Direction |",
        "|---|---:|---:|---|",
    ]
    directions = {
        "davies_bouldin": "lower",
        "calinski_harabasz": "higher",
        "silhouette": "higher",
        "dunn": "higher; Top-2 overlap makes this zero",
        "xie_beni": "lower",
        "explained_variance": "higher",
    }
    for key in METRIC_KEYS:
        lines.append(
            f"| {key} | {summary[key]['mean']:.8f} | {summary[key]['std']:.8f} | {directions[key]} |"
        )
    (output_dir / "cluster_validity_metrics.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--title", default="Anonymous MoE Validation")
    args = parser.parse_args()

    raw = torch.load(
        args.run_dir / "geometry-samples.pt",
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )
    geometry = json.loads(
        (args.run_dir / "geometry-global.json").read_text(encoding="utf-8")
    )
    cluster_summary = write_cluster_outputs(args.run_dir, raw, geometry)
    print(
        json.dumps(
            {
                "run_directory": str(args.run_dir),
                "cluster_summary": cluster_summary,
            },
            default=str,
        )
    )


if __name__ == "__main__":
    main()
