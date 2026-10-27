#!/usr/bin/env python3
"""Write open-weight last-layer t-SNE projection caches without figures."""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

for thread_variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[thread_variable] = "1"

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import davies_bouldin_score
from threadpoolctl import threadpool_limits


SEED = 20260814


def embed(input_path: str) -> dict[str, Any]:
    path = Path(input_path)
    if path.is_dir():
        geometry = json.loads((path / "geometry-global.json").read_text(encoding="utf-8"))
        layer = max(geometry["layers"], key=int)
        sample = geometry["layers"][layer]["sample"]
        hidden = torch.load(
            path / "geometry-samples.pt", map_location="cpu", weights_only=True, mmap=True
        )[layer]
        source = {
            "rows": hidden.float().numpy(),
            "routes": np.asarray(sample["actual_top2"]),
            "identities": sample["identities"],
            "categories": sample["categories"],
            "model": geometry["method"],
            "layer": int(layer),
        }
    else:
        source = np.load(path, allow_pickle=True)
    rows = source["rows"].astype(np.float32)
    routes = source["routes"].astype(int)
    started = time.monotonic()
    with threadpool_limits(limits=1):
        raw_db = float(davies_bouldin_score(rows, routes[:, 0]))
        reduced = PCA(
            n_components=50, svd_solver="randomized", random_state=SEED
        ).fit_transform(rows)
        coordinates = TSNE(
            n_components=2,
            perplexity=100,
            init="pca",
            learning_rate="auto",
            max_iter=1000,
            metric="euclidean",
            random_state=SEED,
            n_jobs=1,
        ).fit_transform(reduced)
    return {
        "coordinates": coordinates,
        "routes": routes,
        "identities": source["identities"],
        "categories": source["categories"],
        "slot0_davies_bouldin": raw_db,
        "metadata": {
            "model": str(source["model"]),
            "input_path": str(Path(input_path).resolve()),
            "layer": int(source["layer"]),
            "sample_size": len(rows),
            "raw_dimensions": rows.shape[1],
            "elapsed_seconds": time.monotonic() - started,
        },
    }


def write_projection_data(
    raw_inputs: list[str], output_root: Path, direct_stem: str, expert_count: int
) -> dict[str, Any]:
    started = time.monotonic()
    with ProcessPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(embed, raw_inputs))

    output_root.mkdir(parents=True, exist_ok=True)
    method_keys = {
        "direct-centered-query-radius-select-formal": "gglr",
        "GGLR": "gglr",
        "sign-bias-original": "loss_free_balancing",
        "sign-bias-sigmoid-normalized": "lfb_gain_normalization",
        "aux-loss-paper-aligned": "auxiliary_loss_balancing",
        "online-kmeans-paper": "online_kmeans",
    }
    rows = []
    for result in results:
        metadata = result["metadata"]
        cache_name = f"{direct_stem}-{Path(metadata['input_path']).stem}.npz"
        np.savez_compressed(
            output_root / cache_name,
            coordinates=result["coordinates"],
            recorded_routes=result["routes"],
            identities=result["identities"],
            categories=result["categories"],
        )
        model = metadata["model"]
        identity = f"{model} {Path(metadata['input_path']).name}".lower()
        key = method_keys.get(
            model,
            next((name for name in ("deepseek", "minimax") if name in identity), model),
        )
        rows.append(
            {
                "key": key,
                "projection_cache": cache_name,
                "metrics": {
                    "original": {
                        "slot0_davies_bouldin": result["slot0_davies_bouldin"],
                    }
                },
            }
        )
    metadata = {
        "models": [result["metadata"] for result in results],
        "rows": rows,
        "expert_count": expert_count,
        "color_label": "recorded expert slot0",
        "all_input_rows_used": True,
        "labels_used_for_projection": False,
        "row_normalization": False,
        "seed": SEED,
        "pca_components": 50,
        "pca_solver": "randomized",
        "cpu_threads_per_model": 1,
        "parallel_models": 2,
        "tsne": {
            "perplexity": 100,
            "init": "pca",
            "learning_rate": "auto",
            "max_iter": 1000,
            "metric": "euclidean",
            "n_jobs": 1,
        },
        "elapsed_seconds": time.monotonic() - started,
    }
    (output_root / f"{direct_stem}.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    metadata = write_projection_data(
        [str(path) for path in config["raw_inputs"]],
        Path(config["output_root"]),
        str(config["direct_stem"]),
        int(config["expert_count"]),
    )
    print(json.dumps(metadata), flush=True)


if __name__ == "__main__":
    main()
