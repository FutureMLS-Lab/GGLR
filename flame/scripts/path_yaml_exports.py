#!/usr/bin/env python3
"""Read the workflow path YAML without adding a package dependency."""

from __future__ import annotations

import argparse
import json
import shlex
from pathlib import Path
from typing import Any


REQUIRED_KEYS = (
    "remote_project_root",
    "python_env_path",
    "dataset.root",
    "dataset.split",
    "tokenizer.path",
    "experiment_output_root",
    "output_weight_root",
    "log_root",
    "metric_output_root",
    "cache.hf_home",
    "cache.hf_datasets",
    "cache.hf_hub",
    "cache.transformers",
    "cache.torch_home",
    "cache.wandb_dir",
    "cache.triton",
    "cache.quack",
    "cache.xdg",
    "tmp_dir",
)


SHELL_EXPORTS = {
    "WORKFLOW_REMOTE_PROJECT_ROOT": "remote_project_root",
    "WORKFLOW_PYTHON_ENV_PATH": "python_env_path",
    "WORKFLOW_DATASET_ROOT": "dataset.root",
    "WORKFLOW_DATASET_SPLIT": "dataset.split",
    "WORKFLOW_TOKENIZER_PATH": "tokenizer.path",
    "WORKFLOW_EXPERIMENT_OUTPUT_ROOT": "experiment_output_root",
    "WORKFLOW_OUTPUT_WEIGHT_ROOT": "output_weight_root",
    "WORKFLOW_LOG_ROOT": "log_root",
    "WORKFLOW_METRIC_OUTPUT_ROOT": "metric_output_root",
    "HF_HOME": "cache.hf_home",
    "HF_DATASETS_CACHE": "cache.hf_datasets",
    "HUGGINGFACE_HUB_CACHE": "cache.hf_hub",
    "TRANSFORMERS_CACHE": "cache.transformers",
    "TORCH_HOME": "cache.torch_home",
    "WANDB_DIR": "cache.wandb_dir",
    "TRITON_CACHE_DIR": "cache.triton",
    "QUACK_CACHE_DIR": "cache.quack",
    "XDG_CACHE_HOME": "cache.xdg",
    "TMPDIR": "tmp_dir",
}

OPTIONAL_SHELL_EXPORTS = {
    "CUDA_VISIBLE_DEVICES": "environment.cuda_visible_devices",
    "TRITON_PTXAS_PATH": "toolchain.triton_ptxas_path",
    "PYTHONPATH": "environment.fla_source_path",
    "QUACK_COMPILE_WORKERS": "environment.quack_compile_workers",
    "TRITON_CACHE_PER_RANK": "environment.triton_cache_per_rank",
}


def _strip_comment(line: str) -> str:
    in_quote: str | None = None
    for idx, char in enumerate(line):
        if char in ("'", '"'):
            in_quote = None if in_quote == char else char
        elif char == "#" and in_quote is None:
            return line[:idx]
    return line


def _parse_scalar(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        return value[1:-1]
    return value


def load_simple_yaml(path: Path) -> dict[str, Any]:
    root: dict[str, Any] = {}
    stack: list[tuple[int, dict[str, Any]]] = [(-1, root)]
    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = _strip_comment(raw_line).rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        if indent % 2:
            raise ValueError(f"{path}:{line_no}: indentation must use two-space levels")
        text = line.strip()
        if ":" not in text:
            raise ValueError(f"{path}:{line_no}: expected 'key: value'")
        key, value = text.split(":", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"{path}:{line_no}: empty key")
        while stack and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        if value.strip():
            parent[key] = _parse_scalar(value)
        else:
            child: dict[str, Any] = {}
            parent[key] = child
            stack.append((indent, child))
    return root


def get_key(data: dict[str, Any], dotted_key: str) -> str:
    current: Any = data
    for part in dotted_key.split("."):
        if not isinstance(current, dict) or part not in current:
            raise KeyError(dotted_key)
        current = current[part]
    if isinstance(current, dict):
        raise TypeError(f"{dotted_key} points to a section, not a value")
    return str(current)


def validate(data: dict[str, Any]) -> None:
    missing = []
    for key in REQUIRED_KEYS:
        try:
            value = get_key(data, key)
        except (KeyError, TypeError):
            missing.append(key)
            continue
        if not value:
            missing.append(key)
    if missing:
        raise ValueError("missing required path keys: " + ", ".join(missing))

    output_root = get_key(data, "experiment_output_root").rstrip("/")
    output_weight_root = get_key(data, "output_weight_root").rstrip("/")
    expected_weight_root = f"{output_root}/checkpoint"
    if output_weight_root != expected_weight_root:
        raise ValueError(
            "output_weight_root must equal experiment_output_root/checkpoint: "
            f"{output_weight_root} != {expected_weight_root}"
        )


def shell_exports(data: dict[str, Any]) -> str:
    lines = []
    for env_name, key in SHELL_EXPORTS.items():
        lines.append(f"export {env_name}={shlex.quote(get_key(data, key))}")
    for env_name, key in OPTIONAL_SHELL_EXPORTS.items():
        try:
            value = get_key(data, key)
        except (KeyError, TypeError):
            continue
        if value:
            lines.append(f"export {env_name}={shlex.quote(value)}")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("check", "json", "shell"))
    parser.add_argument("path_yaml", type=Path)
    args = parser.parse_args()

    data = load_simple_yaml(args.path_yaml)
    validate(data)
    if args.command == "check":
        print(f"OK {args.path_yaml}")
    elif args.command == "json":
        print(json.dumps(data, indent=2, sort_keys=True))
    elif args.command == "shell":
        print(shell_exports(data))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
