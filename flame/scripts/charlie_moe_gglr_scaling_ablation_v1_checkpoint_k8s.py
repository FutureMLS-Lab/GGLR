#!/usr/bin/env python3
"""Read one Formal V3 run YAML without adding a package dependency."""

from __future__ import annotations

import argparse
import json
import re
import shlex
import shutil
from pathlib import Path
from typing import Any, Callable


FORMAL_V3_CHECKPOINT_SCHEMA_IDENTITY = "charlie-moe-formal-v3-training-dcp-v1"
_CHECKPOINT_STEP_PATTERN = re.compile(r"step-([0-9]+)")


RUN_FIELDS = (
    "experiment_identity",
    "execution_mode",
    "model_config",
    "dataset_path",
    "gpu_count",
    "per_gpu_batch_size",
    "gradient_accumulation_steps",
    "optimizer_steps",
    "checkpoint_interval",
    "output_leaf",
    "log_basename",
    "metrics_basename",
    "checkpoint_leaf",
    "manifest_basename",
    "wandb_dir_leaf",
    "wandb_mode",
    "wandb_entity",
    "wandb_project",
    "wandb_configured_run_id",
    "wandb_display_name",
    "wandb_group",
    "wandb_job_type",
)

INTEGER_RUN_FIELDS = {
    "gpu_count",
    "per_gpu_batch_size",
    "gradient_accumulation_steps",
    "optimizer_steps",
    "checkpoint_interval",
    "checkpoint_load_step",
    "deterministic_resume_global_sequence_index",
    "observation_steps",
}

SHELL_EXPORTS = {f"FORMAL_V3_{field.upper()}": field for field in RUN_FIELDS}

OPTIONAL_SHELL_EXPORTS = {
    "FORMAL_V3_LAUNCHER": "launcher",
    "FORMAL_V3_TRAINER_MODULE": "trainer_module",
    "FORMAL_V3_SEED": "seed",
    "CUDA_VISIBLE_DEVICES": "cuda_visible_devices",
    "MASTER_PORT": "master_port",
    "TRITON_CACHE_BASE": "triton_cache_base",
    "CHECKPOINT_LOAD_STEP": "checkpoint_load_step",
    "REPLAY_STREAMING_DATALOADER": "replay_streaming_dataloader",
    "I002_DETERMINISTIC_RESUME_GLOBAL_SEQUENCE_INDEX": "deterministic_resume_global_sequence_index",
    "I002_DETERMINISTIC_SEQUENCE_SEEK_INDEX_PATH": "deterministic_sequence_seek_index_path",
    "FORMAL_V3_OBSERVATION_STEPS": "observation_steps",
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


def load_run_yaml(path: Path) -> dict[str, str | int]:
    data = load_simple_yaml(path)
    return {
        field: int(value, 10) if field in INTEGER_RUN_FIELDS else value
        for field, value in data.items()
    }


def resolve_run_manifest(record: dict[str, str | int], metric_output_root: Path) -> Path:
    return (
        metric_output_root
        / str(record["metrics_basename"])
        / f"{record['manifest_basename']}.json"
    )


def select_retained_checkpoint_steps(
    complete_steps: list[int] | tuple[int, ...],
    milestone_steps: list[int] | tuple[int, ...] | set[int],
) -> tuple[int, ...]:
    complete = tuple(sorted(set(complete_steps)))
    latest = complete[-2:]
    completed_milestones = set(milestone_steps).intersection(complete)
    return tuple(sorted(set(latest).union(completed_milestones)))


def manage_formal_checkpoint_lifecycle(
    *,
    checkpoint_root: Path,
    saved_step: int,
    milestone_steps: set[int] | tuple[int, ...] | list[int],
    schema_identity: str = FORMAL_V3_CHECKPOINT_SCHEMA_IDENTITY,
    emit: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Retain milestones and the latest two synchronously saved checkpoints."""
    checkpoint_root = Path(checkpoint_root)
    step_directories = {
        int(path.name.removeprefix("step-")): path
        for path in checkpoint_root.glob("step-*")
        if _CHECKPOINT_STEP_PATTERN.fullmatch(path.name)
        and path.is_dir()
        and not path.is_symlink()
    }
    complete_steps = tuple(sorted(step_directories))
    keep_steps = select_retained_checkpoint_steps(complete_steps, milestone_steps)
    delete_steps = tuple(step for step in complete_steps if step not in keep_steps)
    for step in delete_steps:
        shutil.rmtree(step_directories[step])
    result = {
        "root": str(checkpoint_root),
        "saved_step": saved_step,
        "complete_steps": complete_steps,
        "keep_steps": keep_steps,
        "delete_steps": delete_steps,
    }
    emit("[checkpoint-lifecycle] " + json.dumps(result, sort_keys=True))
    return result


def shell_exports(record: dict[str, str | int]) -> str:
    lines = []
    for env_name, field in SHELL_EXPORTS.items():
        lines.append(f"export {env_name}={shlex.quote(str(record[field]))}")
    for env_name, field in OPTIONAL_SHELL_EXPORTS.items():
        if field in record:
            lines.append(f"export {env_name}={shlex.quote(str(record[field]))}")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("check", "json", "shell", "manifest"))
    parser.add_argument("run_yaml", type=Path)
    parser.add_argument("--metric-output-root", type=Path)
    args = parser.parse_args()

    record = load_run_yaml(args.run_yaml)
    if args.command == "check":
        print(f"OK {args.run_yaml}")
    elif args.command == "json":
        print(json.dumps(record, indent=2, sort_keys=True))
    elif args.command == "shell":
        print(shell_exports(record))
    elif args.command == "manifest":
        if args.metric_output_root is None:
            parser.error("manifest requires --metric-output-root")
        print(resolve_run_manifest(record, args.metric_output_root))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
