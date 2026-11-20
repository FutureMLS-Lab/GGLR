"""Reproduce the downstream accuracy table from recorded or fresh evaluations."""

import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import yaml


def read_observations(source):
    if source.is_dir():
        for path in sorted(source.glob("*-results.json")):
            result = json.loads(path.read_text())
            metadata = result["repeat_metadata"]
            for task, metrics in result["results"].items():
                yield {
                    **metadata,
                    "task": task,
                    "accuracy": metrics["acc,none"],
                }
    else:
        with source.open(newline="") as handle:
            yield from csv.DictReader(handle)


def table_rows(config, observations):
    repeats = defaultdict(dict)
    for row in observations:
        key = (row["method"], int(row["training_seed"]), row["task"])
        repeats[key][int(row["evaluation_seed"])] = float(row["accuracy"])
    evaluation_seeds = set(config["evaluation_seeds"])
    for method, info in config["methods"].items():
        row = [info["label"]]
        for task in config["tasks"]:
            groups = [repeats[method, seed, task] for seed in info["training_seeds"]]
            if all(evaluation_seeds.issubset(group) for group in groups):
                means = [statistics.mean(group[seed] for seed in config["evaluation_seeds"]) for group in groups]
                row.append(f"{100 * statistics.mean(means):.3f}")
            else:
                row.append("")
        yield row


def main(config_path):
    config = yaml.safe_load(config_path.read_text())
    source = config_path.parent / config["input"]
    if "table_config" in config:
        table_path = config_path.parent / config["table_config"]
        config = yaml.safe_load(table_path.read_text())
    rows = list(table_rows(config, read_observations(source)))
    empty = sum(value == "" for row in rows for value in row[1:])
    if empty:
        print(f"{empty} cells have incomplete evaluation repeats or training seeds.", file=sys.stderr)
    writer = csv.writer(sys.stdout)
    writer.writerow(["Method", *config["tasks"].values()])
    writer.writerows(rows)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
