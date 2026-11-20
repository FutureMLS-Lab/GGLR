"""Reduce saved dispatch and geometry artifacts to the paper's scalar metrics."""

import json
import sys
from pathlib import Path
from statistics import mean

import numpy as np
from sklearn.metrics import davies_bouldin_score


NMI_VARIANTS = {
    "assignment": "token_balanced",
    "assignment_shuffle": "shuffled_token_balanced_seed_20260814",
    "document": "document_balanced",
    "document_shuffle": "shuffled_document_balanced_seed_20260814",
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def off_diagonal_mean(matrix):
    return float(matrix[np.triu_indices(len(matrix), k=1)].mean())


def mean_pairwise_cosine(rows):
    unit = rows / np.linalg.norm(rows, axis=1, keepdims=True)
    return off_diagonal_mean(unit @ unit.T)


def final_layer_metrics(rows, routes, layer):
    labels = np.asarray(routes)[:, 0]
    return {
        "layer": int(layer),
        "sample_tokens": len(rows),
        "visualization_labels": len(np.unique(labels)),
        "davies_bouldin": float(davies_bouldin_score(rows, labels)),
    }


def controlled_metrics(run_dir):
    import torch

    geometry = read_json(run_dir / "geometry-global.json")
    dispatch = read_json(run_dir / "dispatch-global.json")
    scalar_nmi = {
        record["metric_name"]: record["data"]
        for record in dispatch["numeric_records"]
        if record["metric_name"].startswith("category_metrics_per_layer/")
        and record["metric_name"].endswith("/normalized_mutual_information")
    }
    source_nmi = {
        label: mean(
            scalar_nmi[f"category_metrics_per_layer/{layer}/{variant}/normalized_mutual_information"]
            for layer in geometry["layers"]
        )
        for label, variant in NMI_VARIANTS.items()
    }
    raw = torch.load(run_dir / "geometry-samples.pt", map_location="cpu", weights_only=True)
    per_layer = {}
    for layer, record in geometry["layers"].items():
        empirical = record["empirical_centers"]
        active = empirical["active_expert_ids"]
        means = np.asarray([empirical["empirical_centers"][expert] for expert in active])
        counts = np.asarray(empirical["assignment_counts"])[active]
        cosine_distances = np.asarray(empirical["empirical_center_cosine_distance"], dtype=np.float64)
        sample = record["sample"]
        values = raw[sample["raw_hidden_file_key"]].float().numpy().astype(np.float64)
        overall = values.mean(axis=0)
        between = (counts[:, None] * (means - overall) ** 2).sum()
        # Each raw row contributes two unit-mass assignments to the same-sample total.
        total = 2 * ((values - overall) ** 2).sum()
        router = record["router_rows"]
        per_layer[layer] = {
            "input_separation": off_diagonal_mean(cosine_distances[np.ix_(active, active)]),
            "explained_fraction": float(between / total),
            "router_row_cosine": (
                1.0 - off_diagonal_mean(np.asarray(router["row_cosine_distance"]))
                if router["status"] == "APPLICABLE" else None
            ),
        }
    final = geometry["layers"]["15"]["sample"]
    final_rows = raw[final["raw_hidden_file_key"]].float().numpy()
    return {
        **layer_means(per_layer),
        "source_nmi": source_nmi,
        "final_layer": final_layer_metrics(final_rows, final["actual_top2"], 15),
        "per_layer": per_layer,
    }


def public_metrics(path):
    with np.load(path, allow_pickle=False) as capture:
        sums = capture["population_sums"]
        counts = capture["population_counts"]
        per_layer = {}
        for layer, (layer_sums, layer_counts) in enumerate(zip(sums, counts, strict=True)):
            active = layer_counts > 0
            centers = layer_sums[active].astype(np.float64) / layer_counts[active, None]
            learned_rows = f"router_rows_{layer}"
            per_layer[str(layer)] = {
                "input_separation": 1.0 - mean_pairwise_cosine(centers),
                "router_row_cosine": (
                    mean_pairwise_cosine(capture[learned_rows].astype(np.float64))
                    if learned_rows in capture else None
                ),
            }
        return {
            "model": capture["model"].item(),
            "revision": capture["revision"].item(),
            "native_top_k": int(capture["native_top_k"]),
            "sample_seed": int(capture["sample_seed"]),
            **layer_means(per_layer),
            "final_layer": final_layer_metrics(capture["rows"], capture["routes"], capture["layer"]),
            "per_layer": per_layer,
        }


def layer_means(per_layer):
    means = {}
    for key in next(iter(per_layer.values())):
        values = [metrics[key] for metrics in per_layer.values() if metrics[key] is not None]
        means[key] = mean(values) if values else None
    return means


def main():
    config = read_json(sys.argv[1])
    metrics = {
        "controlled": {
            method: controlled_metrics(Path(run_dir))
            for method, run_dir in config["controlled_runs"].items()
        },
        "public_models": {
            name: public_metrics(Path(capture))
            for name, capture in config["public_model_captures"].items()
        },
    }
    output = Path(config["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
