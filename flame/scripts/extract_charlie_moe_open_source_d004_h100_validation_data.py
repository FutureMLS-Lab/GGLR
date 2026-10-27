#!/usr/bin/env python3
"""Extract D004 H100 validation tables without report figures or HTML."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterable

import numpy as np


METHOD_ORDER = [
    "direct-centered-query-radius-select-formal",
    "sign-bias-sigmoid-normalized",
    "online-kmeans-paper",
    "aux-loss-paper-aligned",
    "sign-bias-original",
]

METHOD_LABELS = {
    "direct-centered-query-radius-select-formal": "GGLR",
    "aux-loss-paper-aligned": "Auxiliary Loss",
    "sign-bias-original": "Sign Original",
    "sign-bias-sigmoid-normalized": "Sign Normalized",
    "online-kmeans-paper": "Online K-means",
}


def kubectl_base(args: argparse.Namespace) -> list[str]:
    if args.mode == "local":
        return []
    return [
        "kubectl",
        "--kubeconfig",
        str(args.kubeconfig),
        "exec",
        "-n",
        args.namespace,
        args.pod,
        "--",
    ]


def remote_bytes(args: argparse.Namespace, command: list[str]) -> bytes:
    return subprocess.run(
        [*kubectl_base(args), *command], check=True, stdout=subprocess.PIPE
    ).stdout


def discover_runs(args: argparse.Namespace) -> list[dict[str, Any]]:
    output = remote_bytes(
        args,
        [
            "find",
            str(args.validation_root),
            "-mindepth",
            "2",
            "-maxdepth",
            "2",
            "-type",
            "f",
            "-name",
            "*--manifest.json",
            "-print",
        ],
    ).decode()
    runs: list[dict[str, Any]] = []
    for manifest_path in sorted(filter(None, output.splitlines())):
        manifest = json.loads(remote_bytes(args, ["cat", manifest_path]))
        method_key = str(manifest["method"])
        method = METHOD_LABELS[method_key]
        display_name = str(manifest["display_name"])
        checkpoint_path = str(manifest["checkpoint"]["path"])
        step = int(re.search(r"/step-(\d+)$", checkpoint_path).group(1))
        output_dir = str(Path(manifest_path).parent)
        geometry_manifest_paths = [
            path
            for path in remote_bytes(
                args,
                [
                    "find",
                    output_dir,
                    "-maxdepth",
                    "1",
                    "-type",
                    "f",
                    "-name",
                    "*--geometry-manifest.json",
                    "-print",
                ],
            )
            .decode()
            .splitlines()
            if path
        ]
        if not geometry_manifest_paths:
            continue
        geometry_manifest_path = geometry_manifest_paths[0]
        geometry_manifest = json.loads(
            remote_bytes(args, ["cat", geometry_manifest_path])
        )
        runs.append(
            {
                "method": method,
                "method_key": method_key,
                "step": step,
                "display_name": display_name,
                "checkpoint": checkpoint_path,
                "checkpoints": [checkpoint_path],
                "source_dir": output_dir,
                "group": str(manifest["group"]),
                "seed": manifest.get("seed"),
                "validation_seed": manifest.get("validation_seed"),
                "shifted_targets": int(manifest["dataset"]["actual_shifted_targets"]),
                "dispatch_path": str(manifest["global_artifact_path"]),
                "geometry_path": str(geometry_manifest["artifacts"]["global"]),
            }
        )
    return sorted(runs, key=lambda run: (METHOD_ORDER.index(run["method_key"]), run["step"]))


def retain_metric(name: str) -> bool:
    parts = name.split("/")
    prefix = parts[0]
    if prefix == "validation_metrics":
        return name == "validation_metrics/val/lm_loss"
    if prefix == "paper_summary":
        return True
    if prefix == "load_metrics_per_layer" and len(parts) == 3:
        return parts[-1] in {"maxvio", "mard", "normalized_entropy"}
    if prefix == "window_load_metrics_per_layer" and len(parts) == 3:
        return parts[-1] in {"mard_p95", "maxvio_p95"}
    if prefix == "category_metrics_per_layer":
        return parts[-1] == "normalized_mutual_information"
    return False


def stream_scalar_metrics(
    args: argparse.Namespace, run: dict[str, Any]
) -> list[dict[str, Any]]:
    artifact = json.loads(remote_bytes(args, ["cat", run["dispatch_path"]]))
    return [
        {
            "method": run["method"],
            "step": run["step"],
            "metric": record["metric_name"],
            "value": float(record["data"]),
        }
        for record in artifact["numeric_records"]
        if retain_metric(record["metric_name"])
    ]


def geometry_metrics(
    args: argparse.Namespace, run: dict[str, Any]
) -> list[dict[str, Any]]:
    remote_script = r'''import json, sys

artifact = json.load(open(sys.argv[1], encoding="utf-8"))
output = []
for layer_id, layer in sorted(artifact["layers"].items(), key=lambda item: int(item[0])):
    empirical = layer["empirical_centers"]
    router = layer["router_rows"]
    values = {
        "empirical_center_distance_mean": empirical["mean_separation"],
        "explained_fraction": empirical["explained_fraction"],
    }
    if router["status"] == "APPLICABLE":
        values["router_row_cosine_mean"] = router["mean_pairwise_cosine"]
    for metric, value in values.items():
        output.append({"layer": int(layer_id), "metric": metric, "value": value})
print(json.dumps(output, separators=(",", ":")))
'''
    summarized = json.loads(
        remote_bytes(
            args,
            [
                str(args.remote_python),
                "-c",
                remote_script,
                run["geometry_path"],
            ],
        )
    )
    return [
        {"method": run["method"], "step": run["step"], **row}
        for row in summarized
    ]


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def scalar_lookup(rows: Iterable[dict[str, Any]]) -> dict[tuple[str, int, str], float]:
    return {
        (row["method"], int(row["step"]), row["metric"]): float(row["value"])
        for row in rows
    }


def mean_layer_metric(
    scalar: dict[tuple[str, int, str], float],
    method: str,
    step: int,
    prefix: str,
    suffix: str,
) -> float:
    pattern = re.compile(rf"^{re.escape(prefix)}/\d+/{re.escape(suffix)}$")
    values = [
        value
        for (current_method, current_step, name), value in scalar.items()
        if current_method == method
        and current_step == step
        and pattern.match(name)
    ]
    return float(np.mean(values)) if values else float("nan")


def mean_geometry_metric(
    rows: list[dict[str, Any]], method: str, step: int, metric: str
) -> float:
    values = [
        row["value"]
        for row in rows
        if row["method"] == method
        and row["step"] == step
        and row["metric"] == metric
    ]
    return float(np.mean(values)) if values else float("nan")


def write_summary(
    output_dir: Path,
    runs: list[dict[str, Any]],
    scalar_rows: list[dict[str, Any]],
    geometry_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    scalar = scalar_lookup(scalar_rows)
    stages = sorted({run["step"] for run in runs})
    final = stages[-1]
    early = stages[0] if len(stages) > 1 else None

    def exact(method: str, step: int, metric: str) -> float:
        return scalar[(method, step, metric)]

    summary: dict[str, Any] = {"runs": runs, "methods": {}}
    for method_key in METHOD_ORDER:
        method = METHOD_LABELS[method_key]
        loss_early = (
            exact(method, early, "validation_metrics/val/lm_loss")
            if early is not None
            else None
        )
        loss_final = exact(method, final, "validation_metrics/val/lm_loss")
        mard = mean_layer_metric(
            scalar, method, final, "load_metrics_per_layer", "mard"
        )
        maxvio = mean_layer_metric(
            scalar, method, final, "load_metrics_per_layer", "maxvio"
        )
        center_distance = mean_geometry_metric(
            geometry_rows, method, final, "empirical_center_distance_mean"
        )
        router_cosine = mean_geometry_metric(
            geometry_rows, method, final, "router_row_cosine_mean"
        )
        explained_fraction = mean_geometry_metric(
            geometry_rows, method, final, "explained_fraction"
        )
        category_nmi = {
            kind: mean_layer_metric(
                scalar, method, final, "category_metrics_per_layer",
                kind + "/normalized_mutual_information",
            )
            for kind in (
                "token_balanced", "document_balanced",
                "shuffled_token_balanced_seed_20260814",
                "shuffled_document_balanced_seed_20260814",
            )
        }
        summary["methods"][method] = {
            "loss_75pct": loss_early,
            "loss_final": loss_final,
            "loss_reduction": (
                loss_early - loss_final if loss_early is not None else None
            ),
            "final_mean_layer_mard": mard,
            "final_mean_layer_maxvio": maxvio,
            "final_mean_center_distance": center_distance,
            "final_mean_router_row_cosine": router_cosine
            if math.isfinite(router_cosine)
            else None,
            "final_mean_explained_fraction": explained_fraction,
            "final_mean_source_category_nmi": category_nmi,
        }

    summary["final_loss_ranking"] = sorted(
        [METHOD_LABELS[key] for key in METHOD_ORDER],
        key=lambda method: summary["methods"][method]["loss_final"],
    )
    summary["final_load_ranking"] = sorted(
        [METHOD_LABELS[key] for key in METHOD_ORDER],
        key=lambda method: summary["methods"][method]["final_mean_layer_mard"],
    )
    prefix_counts = Counter(row["metric"].split("/", 1)[0] for row in scalar_rows)
    summary["selected_scalar_metric_record_counts"] = dict(sorted(prefix_counts.items()))
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    mode = str(config.get("mode", "k8s" if "pod" in config else "local"))
    settings = argparse.Namespace(
        mode=mode,
        kubeconfig=config.get("kubeconfig"),
        namespace=config.get("namespace"),
        pod=config.get("pod"),
        validation_root=Path(config["validation_root"]),
        output_dir=Path(config["output_dir"]),
        remote_python=sys.executable if mode == "local" else str(config["remote_python"]),
    )
    settings.output_dir.mkdir(parents=True, exist_ok=True)
    runs = discover_runs(settings)

    def analyze_run(
        run: dict[str, Any],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        return stream_scalar_metrics(settings, run), geometry_metrics(settings, run)

    with ThreadPoolExecutor(max_workers=min(5, len(runs))) as pool:
        analyzed = list(pool.map(analyze_run, runs))
    for run, (scalar_batch, _) in zip(runs, analyzed, strict=True):
        run["scalars"] = {row["metric"]: row["value"] for row in scalar_batch}
    scalar_rows = [
        row for scalar_batch, _ in analyzed for row in scalar_batch
    ]
    geometry_rows = [
        row for _, geometry_batch in analyzed for row in geometry_batch
    ]
    write_csv(
        settings.output_dir / "scalar_metrics.csv",
        scalar_rows,
        ["method", "step", "metric", "value"],
    )
    write_csv(
        settings.output_dir / "geometry_metrics.csv",
        geometry_rows,
        ["method", "step", "layer", "metric", "value"],
    )
    write_summary(settings.output_dir, runs, scalar_rows, geometry_rows)
    print(str(settings.output_dir / "summary.json"))


if __name__ == "__main__":
    main()
