#!/usr/bin/env python3
"""Summarize persisted expert-function specialization metrics."""

from __future__ import annotations

import argparse
import gzip
import json
import statistics
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np


PROTOCOL = {
    "domain": (
        "Canonical dataset-source category versus actual expert assignment; "
        "token-balanced counts every Top2 slot; document-balanced normalizes "
        "assignments within each document before summing. "
        "NMI=MI/sqrt(Hcategory*Hexpert). Source labels are not semantic gold "
        "task labels."
    ),

}

CATEGORY_KINDS = (
    "token_balanced",
    "document_balanced",
    "shuffled_token_balanced_seed_20260814",
    "shuffled_document_balanced_seed_20260814",
)
CATEGORY_FIELDS = ("normalized_mutual_information",)


def load_bundle(path: Path) -> dict[str, Any]:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            return json.load(handle)
    return json.loads(path.read_text(encoding="utf-8"))


def layer_record(run: dict[str, Any], layer: int) -> dict[str, Any]:
    scalars = run["scalars"]
    domain = {}
    for kind in CATEGORY_KINDS:
        prefix = f"category_metrics_per_layer/{layer}/{kind}/"
        domain[kind] = {
            field: scalars.get(prefix + field) for field in CATEGORY_FIELDS
        }

    return {
        "layer": layer,
        "dataset_source_specialization": domain,
    }


def summarize_layers(layers: list[dict[str, Any]]) -> dict[str, float]:
    summary: dict[str, float] = {}
    summary["source_token_nmi_layer_mean"] = float(
        np.mean(
            [
                layer["dataset_source_specialization"]["token_balanced"][
                    "normalized_mutual_information"
                ]
                for layer in layers
            ]
        )
    )
    summary["source_document_nmi_layer_mean"] = float(
        np.mean(
            [
                layer["dataset_source_specialization"]["document_balanced"][
                    "normalized_mutual_information"
                ]
                for layer in layers
            ]
        )
    )
    return summary


def run_record(run: dict[str, Any], layers: list[int]) -> dict[str, Any]:
    layer_records = [layer_record(run, layer) for layer in layers]
    return {
        "group": run["group"],
        "method": run["method"],
        "seed": run["seed"],
        "source_dir": run["source_dir"],
        "checkpoint": run["checkpoints"][0],
        "layers": layer_records,
        "summary": summarize_layers(layer_records),
    }


def aggregate_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: OrderedDict[tuple[str, str], list[dict[str, Any]]] = OrderedDict()
    for record in records:
        grouped.setdefault((record["group"], record["method"]), []).append(record)

    aggregates = []
    for (group, method), members in grouped.items():
        metrics = OrderedDict()
        for metric in members[0]["summary"]:
            per_seed = [
                {"seed": member["seed"], "value": member["summary"][metric]}
                for member in members
            ]
            values = [item["value"] for item in per_seed]
            metrics[metric] = {
                "per_seed": per_seed,
                "mean": float(statistics.fmean(values)),
                "std": float(statistics.stdev(values)) if len(values) > 1 else None,
            }
        aggregates.append(
            {
                "group": group,
                "method": method,
                "seed_count": len(members),
                "metrics": metrics,
            }
        )
    return aggregates


def select_runs(report: dict[str, Any], group_order: list[str]) -> list[dict[str, Any]]:
    return [
        run
        for group in group_order
        for run in report["runs"]
        if run["group"] == group
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    report = load_bundle(Path(config["runs_manifest"]))
    layers = [int(layer) for layer in config["layers"]]
    selected = select_runs(report, list(config["run_groups"]))
    records = [run_record(run, layers) for run in selected]
    document = {
        "source_bundle": str(config["runs_manifest"]),
        "protocol": {
            **PROTOCOL,
            "layers": layers,
            "run_groups": list(config["run_groups"]),
            "layer_mean": "arithmetic mean over configured layers",
            "multi_seed_statistics": {
                "mean": "arithmetic mean over recorded per-seed layer means",
                "std": "sample standard deviation, ddof=1",
                "single_seed_std": None,
            },
        },
        "runs": records,
        "aggregates": aggregate_records(records),
    }
    output = Path(config["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(document, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"output": str(output), "run_count": len(records)}))


if __name__ == "__main__":
    main()

