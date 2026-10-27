#!/usr/bin/env python3
"""Compute original-space silhouette and expert-overlap metrics from geometry data."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import torch
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits


SEED = 20260814
SILHOUETTE_SAMPLE_SIZE = 2048
EO_NEIGHBORS = (10, 15, 50)


def load_inputs(method: dict[str, object], layer: int) -> tuple[dict, torch.Tensor, np.ndarray, np.ndarray, np.ndarray]:
    source = Path(str(method["source"]))
    geometry = json.loads((source / "geometry-global.json").read_text(encoding="utf-8"))
    sample = geometry["layers"][str(layer)]["sample"]
    saved = torch.load(
        source / "geometry-samples.pt",
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )[str(layer)]
    rows = saved.float().numpy()
    routes = np.asarray(sample["actual_top2"], dtype=int)
    labels = routes[:, 0]
    data = rows.astype(np.float64)
    return geometry, saved, rows, data, labels


def compute_eo(data: np.ndarray, labels: np.ndarray, neighbor_sizes: tuple[int, ...]) -> dict[str, float]:
    neighbors = (
        NearestNeighbors(
            n_neighbors=max(neighbor_sizes),
            metric="euclidean",
            algorithm="brute",
            n_jobs=1,
        )
        .fit(data)
        .kneighbors(return_distance=False)
    )
    return {
        str(size): float(np.mean(labels[neighbors[:, :size]] != labels[:, None]))
        for size in neighbor_sizes
    }


def compute_method(
    method: dict[str, object],
    layer: int,
    expert_count: int,
    silhouette_sample_size: int,
    seed: int,
    neighbor_sizes: tuple[int, ...],
) -> dict[str, object]:
    started = time.monotonic()
    geometry, saved, rows, data, labels = load_inputs(method, layer)
    with threadpool_limits(limits=1):
        sc = float(
            silhouette_score(
                rows,
                labels,
                sample_size=silhouette_sample_size,
                random_state=seed,
            )
        )
        eo = compute_eo(data, labels, neighbor_sizes)
        db = float(davies_bouldin_score(rows, labels))
    counts = np.bincount(labels, minlength=expert_count)
    return {
        "method": str(method["key"]),
        "label": str(method["label"]),
        "source_method": geometry["method"],
        "source_dir": str(method["source"]),
        "layer": layer,
        "sample_count": int(rows.shape[0]),
        "hidden_dim": int(rows.shape[1]),
        "saved_dtype": str(saved.dtype),
        "active_experts": int(np.count_nonzero(counts)),
        "empty_experts": np.flatnonzero(counts == 0).tolist(),
        "class_counts": counts.tolist(),
        "SC_reused": sc,
        "DB": db,
        "EO": eo,
        "elapsed_seconds": time.monotonic() - started,
    }


def main() -> None:
    config = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    layer = int(config["layer"])
    expert_count = int(config["expert_count"])
    seed = int(config.get("seed", SEED))
    silhouette_sample_size = int(
        config.get("silhouette_sample_size", SILHOUETTE_SAMPLE_SIZE)
    )
    neighbor_sizes = tuple(
        int(size) for size in config.get("eo_neighbors", EO_NEIGHBORS)
    )
    torch.set_num_threads(1)
    runs = [
        compute_method(
            method,
            layer,
            expert_count,
            silhouette_sample_size,
            seed,
            neighbor_sizes,
        )
        for method in config["methods"]
    ]
    document = {
        "protocol": {
            "layer": layer,
            "space": "raw expert-input hidden",
            "labels": "actual_top2 first recorded expert",
            "distance": "euclidean",
            "eo_neighbors": list(neighbor_sizes),
            "neighbor_self_excluded": True,
            "sc_reused_sample_count": silhouette_sample_size,
            "sc_reused_seed": seed,
        },
        "runs": runs,
    }
    output = Path(config["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "run_count": len(runs)}))


if __name__ == "__main__":
    main()
