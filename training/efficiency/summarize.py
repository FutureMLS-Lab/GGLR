"""Recompute the paired B200 training-efficiency results."""

import csv
from pathlib import Path
from statistics import mean


def read_steps(path):
    """Read the recorded elapsed times and per-GPU throughput by method and step."""
    methods = {}
    with path.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            steps = methods.setdefault(row["method"], {})
            steps[int(row["step"])] = (int(row["elapsed_ms"]), int(row["tokens_per_second_per_gpu"]))
    return methods


def main():
    methods = read_steps(Path(__file__).with_name("steps.csv"))
    print("method,seconds_per_step,tokens_per_second_per_gpu")
    for method, steps in methods.items():
        seconds_per_step = (steps[100][0] - steps[50][0]) / (100 - 50) / 1000
        throughput = mean(steps[step][1] for step in range(51, 101))
        print(f"{method},{seconds_per_step:.5f},{throughput:.2f}")


if __name__ == "__main__":
    main()
