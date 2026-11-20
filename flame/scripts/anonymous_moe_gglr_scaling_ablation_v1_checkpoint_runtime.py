#!/usr/bin/env python3
"""Read one Formal V3 run YAML without adding a package dependency."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import shlex
import shutil
import stat
import tempfile
from pathlib import Path
from typing import Any, Callable


FORMAL_V3_CHECKPOINT_SCHEMA_IDENTITY = "anonymous-moe-formal-v3-training-dcp-v1"
_CHECKPOINT_STEP_PATTERN = re.compile(r"step-([0-9]+)")
_DCP_PAYLOAD_PATTERN = re.compile(r"__[0-9]+_[0-9]+\.distcp")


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

OPTIONAL_RUN_FIELDS = (
    "cuda_visible_devices",
    "master_port",
    "triton_cache_base",
    "checkpoint_load_step",
    "replay_streaming_dataloader",
    "deterministic_resume_global_sequence_index",
    "deterministic_sequence_seek_index_path",
)

INTEGER_RUN_FIELDS = {
    "gpu_count",
    "per_gpu_batch_size",
    "gradient_accumulation_steps",
    "optimizer_steps",
    "checkpoint_interval",
    "checkpoint_load_step",
    "deterministic_resume_global_sequence_index",
}

SHELL_EXPORTS = {f"FORMAL_V3_{field.upper()}": field for field in RUN_FIELDS}

OPTIONAL_SHELL_EXPORTS = {
    "CUDA_VISIBLE_DEVICES": "cuda_visible_devices",
    "MASTER_PORT": "master_port",
    "TRITON_CACHE_BASE": "triton_cache_base",
    "CHECKPOINT_LOAD_STEP": "checkpoint_load_step",
    "REPLAY_STREAMING_DATALOADER": "replay_streaming_dataloader",
    "I002_DETERMINISTIC_RESUME_GLOBAL_SEQUENCE_INDEX": "deterministic_resume_global_sequence_index",
    "I002_DETERMINISTIC_SEQUENCE_SEEK_INDEX_PATH": "deterministic_sequence_seek_index_path",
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
    missing = [field for field in RUN_FIELDS if field not in data]
    if missing:
        raise ValueError("missing required run fields: " + ", ".join(missing))

    unknown = sorted(set(data) - set(RUN_FIELDS) - set(OPTIONAL_RUN_FIELDS))
    if unknown:
        raise ValueError("unknown run fields: " + ", ".join(unknown))

    record: dict[str, str | int] = {}
    for field in (*RUN_FIELDS, *OPTIONAL_RUN_FIELDS):
        if field not in data:
            continue
        value = data[field]
        if isinstance(value, dict):
            raise ValueError(f"run field must be a scalar: {field}")
        if not value.strip():
            raise ValueError(f"run field must not be blank: {field}")
        if field in INTEGER_RUN_FIELDS:
            try:
                integer_value = int(value, 10)
            except ValueError as error:
                raise ValueError(f"run field must be a base-ten integer: {field}") from error
            if integer_value <= 0:
                raise ValueError(f"run field must be positive: {field}")
            record[field] = integer_value
        else:
            record[field] = value
    return record


def resolve_run_manifest(record: dict[str, str | int], metric_output_root: Path) -> Path:
    return (
        metric_output_root
        / str(record["metrics_basename"])
        / f"{record['manifest_basename']}.json"
    )


def validate_checkpoint_complete(checkpoint_path: Path) -> bool:
    checkpoint_path = Path(checkpoint_path)
    if (
        not checkpoint_path.is_dir()
        or checkpoint_path.is_symlink()
        or _CHECKPOINT_STEP_PATTERN.fullmatch(checkpoint_path.name) is None
    ):
        return False
    metadata = checkpoint_path / ".metadata"
    if (
        not metadata.is_file()
        or metadata.is_symlink()
        or metadata.stat().st_size == 0
        or (checkpoint_path / ".metadata.tmp").exists()
    ):
        return False
    payloads = [
        path
        for path in checkpoint_path.iterdir()
        if _DCP_PAYLOAD_PATTERN.fullmatch(path.name) is not None
    ]
    return bool(payloads) and all(
        path.is_file() and not path.is_symlink() and path.stat().st_size > 0
        for path in payloads
    )


def select_retained_checkpoint_steps(
    complete_steps: list[int] | tuple[int, ...],
    milestone_steps: list[int] | tuple[int, ...] | set[int],
) -> tuple[int, ...]:
    complete = tuple(sorted(set(complete_steps)))
    latest = complete[-2:]
    completed_milestones = set(milestone_steps).intersection(complete)
    return tuple(sorted(set(latest).union(completed_milestones)))


def _checkpoint_step_directories(checkpoint_root: Path) -> dict[int, Path]:
    checkpoint_root = Path(checkpoint_root)
    if not checkpoint_root.is_dir() or checkpoint_root.is_symlink():
        raise RuntimeError(
            f"checkpoint root must be one real directory: {checkpoint_root}"
        )
    step_directories: dict[int, Path] = {}
    for path in checkpoint_root.iterdir():
        match = _CHECKPOINT_STEP_PATTERN.fullmatch(path.name)
        if match is None or not path.is_dir() or path.is_symlink():
            continue
        step = int(match.group(1))
        if step in step_directories:
            raise RuntimeError(
                f"checkpoint root has ambiguous numeric directories for step {step}"
            )
        step_directories[step] = path
    return step_directories


def _checkpoint_directory_names(checkpoint_root: Path) -> list[str]:
    return sorted(
        path.name
        for path in Path(checkpoint_root).iterdir()
        if path.name.startswith("step-")
    )


def _checkpoint_tree_bytes(checkpoint_path: Path) -> int:
    total = 0
    for directory, directory_names, file_names in os.walk(
        checkpoint_path, followlinks=False
    ):
        for name in directory_names:
            path = Path(directory, name)
            mode = os.stat(path, follow_symlinks=False).st_mode
            if stat.S_ISLNK(mode):
                raise RuntimeError(
                    f"checkpoint deletion candidate contains a symlink: {path}"
                )
        for name in file_names:
            path = Path(directory, name)
            file_stat = os.stat(path, follow_symlinks=False)
            if not stat.S_ISREG(file_stat.st_mode):
                raise RuntimeError(
                    f"checkpoint deletion candidate contains a non-regular file: {path}"
                )
            total += file_stat.st_size
    return total


def _full_dcp_checkpoint_inspection(checkpoint_path: Path) -> dict[str, int]:
    if not validate_checkpoint_complete(checkpoint_path):
        raise RuntimeError(f"checkpoint is not complete: {checkpoint_path}")

    from torch.distributed.checkpoint import FileSystemReader

    try:
        metadata = FileSystemReader(str(checkpoint_path)).read_metadata()
    except Exception as exc:
        raise RuntimeError(
            f"DCP metadata is not parseable: {checkpoint_path}"
        ) from exc

    state_dict_metadata = getattr(metadata, "state_dict_metadata", None)
    storage_data = getattr(metadata, "storage_data", None)
    if not state_dict_metadata:
        raise RuntimeError(f"DCP metadata contains no state entries: {checkpoint_path}")
    if not storage_data:
        raise RuntimeError(f"DCP metadata contains no storage entries: {checkpoint_path}")

    referenced_payloads: set[str] = set()
    byte_ranges = 0
    for storage_info in storage_data.values():
        relative_path_value = getattr(storage_info, "relative_path", None)
        offset_value = getattr(storage_info, "offset", None)
        length_value = getattr(storage_info, "length", None)
        if relative_path_value is None or offset_value is None or length_value is None:
            raise RuntimeError(
                f"DCP storage entry is missing path or byte-range metadata: {checkpoint_path}"
            )
        relative_path = Path(os.fspath(relative_path_value))
        if (
            relative_path.is_absolute()
            or len(relative_path.parts) != 1
            or _DCP_PAYLOAD_PATTERN.fullmatch(relative_path.name) is None
        ):
            raise RuntimeError(
                f"DCP metadata references an invalid payload path: {relative_path}"
            )
        payload_path = checkpoint_path / relative_path
        payload_stat = os.stat(payload_path, follow_symlinks=False)
        if not stat.S_ISREG(payload_stat.st_mode) or payload_stat.st_size <= 0:
            raise RuntimeError(
                f"DCP metadata references a missing or empty payload: {payload_path}"
            )
        offset = int(offset_value)
        length = int(length_value)
        if offset < 0 or length <= 0 or offset + length > payload_stat.st_size:
            raise RuntimeError(
                "DCP metadata byte range exceeds its payload: "
                f"path={payload_path} offset={offset} length={length} "
                f"payload_bytes={payload_stat.st_size}"
            )
        referenced_payloads.add(relative_path.name)
        byte_ranges += 1

    actual_payloads = {
        path.name
        for path in checkpoint_path.iterdir()
        if _DCP_PAYLOAD_PATTERN.fullmatch(path.name) is not None
    }
    if referenced_payloads != actual_payloads:
        raise RuntimeError(
            "DCP payload inventory differs from metadata references: "
            f"referenced={sorted(referenced_payloads)} actual={sorted(actual_payloads)}"
        )
    return {
        "state_entries": len(state_dict_metadata),
        "storage_entries": len(storage_data),
        "referenced_payloads": len(referenced_payloads),
        "byte_ranges": byte_ranges,
    }


def _checkpoint_structure_marker_path(
    checkpoint_root: Path, schema_identity: str
) -> Path:
    if re.fullmatch(r"[a-z0-9][a-z0-9._-]*", schema_identity) is None:
        raise RuntimeError(
            "checkpoint lifecycle schema identity must be one filesystem-safe value"
        )
    return checkpoint_root / (
        ".anonymous-moe-checkpoint-structure-checked-"
        f"{schema_identity}.json"
    )


def _write_json_atomically(path: Path, payload: dict[str, Any]) -> None:
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f"{path.name}.tmp-",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
        temporary_path = None
        directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _emit_checkpoint_lifecycle_event(
    emit: Callable[[str], None], payload: dict[str, Any]
) -> None:
    emit("[checkpoint-lifecycle] " + json.dumps(payload, sort_keys=True))


def manage_formal_checkpoint_lifecycle(
    *,
    checkpoint_root: Path,
    saved_step: int,
    milestone_steps: set[int] | tuple[int, ...] | list[int],
    schema_identity: str = FORMAL_V3_CHECKPOINT_SCHEMA_IDENTITY,
    emit: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Inspect once and retain milestones plus the latest two complete checkpoints."""
    checkpoint_root = Path(checkpoint_root)
    step_directories = _checkpoint_step_directories(checkpoint_root)
    complete_directories = {
        step: path
        for step, path in step_directories.items()
        if validate_checkpoint_complete(path)
    }
    saved_step = int(saved_step)
    if saved_step not in complete_directories:
        raise RuntimeError(
            f"synchronous checkpoint save did not produce a complete step-{saved_step}"
        )
    reached_milestones = {
        int(step) for step in milestone_steps if 0 < int(step) <= saved_step
    }
    missing_milestones = sorted(reached_milestones.difference(complete_directories))
    if missing_milestones:
        raise RuntimeError(
            "reached checkpoint milestones are missing or incomplete: "
            f"{missing_milestones}"
        )

    # The code version selects the first-inspection record; it is not a
    # training precondition. Without recorded version/root metadata, keep the
    # existing per-run inspection scope rather than inventing a shared identity.
    code_version = os.environ.get("ANONYMOUS_MOE_CHECKPOINT_CODE_VERSION", "").strip()
    shared_root = os.environ.get("ANONYMOUS_MOE_CHECKPOINT_STRUCTURE_ROOT", "").strip()
    inspection_root = checkpoint_root
    if code_version and shared_root:
        inspection_root = Path(shared_root) / code_version
    inspection_root.mkdir(parents=True, exist_ok=True)
    marker_path = _checkpoint_structure_marker_path(inspection_root, schema_identity)
    expected_marker_identity = {
        "schema_identity": schema_identity,
        "code_version": code_version,
    }
    # Only first-inspection bookkeeping is serialized across independent runs.
    # The completed marker is written atomically after the real DCP inspection.
    with marker_path.with_suffix(".lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if marker_path.exists():
            marker = json.loads(marker_path.read_text(encoding="utf-8"))
            inspection = {
                "mode": "marker-reused",
                "marker": str(marker_path),
                "verified_step": marker.get("verified_step"),
                "verified_checkpoint": marker.get("verified_checkpoint"),
            }
        else:
            summary = _full_dcp_checkpoint_inspection(
                complete_directories[saved_step]
            )
            marker = {
                **expected_marker_identity,
                "verified_step": saved_step,
                "verified_checkpoint": str(complete_directories[saved_step]),
                "inspection": summary,
            }
            _write_json_atomically(marker_path, marker)
            inspection = {
                "mode": "full",
                "marker": str(marker_path),
                "verified_step": saved_step,
                **summary,
            }
    _emit_checkpoint_lifecycle_event(
        emit,
        {
            "event": "structure_inspection",
            "root": str(checkpoint_root),
            "code_version": code_version,
            "schema_identity": schema_identity,
            **inspection,
        },
    )

    complete_steps = tuple(sorted(complete_directories))
    keep_steps = select_retained_checkpoint_steps(
        complete_steps, milestone_steps
    )
    delete_steps = tuple(step for step in complete_steps if step not in keep_steps)
    candidate_bytes_by_step = {
        str(step): _checkpoint_tree_bytes(complete_directories[step])
        for step in delete_steps
    }
    before = _checkpoint_directory_names(checkpoint_root)
    candidate_bytes = sum(candidate_bytes_by_step.values())
    _emit_checkpoint_lifecycle_event(
        emit,
        {
            "event": "before_cleanup",
            "root": str(checkpoint_root),
            "complete_steps": list(complete_steps),
            "keep_steps": list(keep_steps),
            "delete_steps": list(delete_steps),
            "candidate_bytes": candidate_bytes,
            "candidate_bytes_by_step": candidate_bytes_by_step,
            "before": before,
            "delete_action": "shutil.rmtree",
        },
    )

    deleted_steps: list[int] = []
    try:
        for step in delete_steps:
            path = complete_directories[step]
            if path.parent != checkpoint_root or not validate_checkpoint_complete(path):
                raise RuntimeError(
                    f"checkpoint deletion candidate changed before removal: {path}"
                )
            shutil.rmtree(path)
            deleted_steps.append(step)
    except Exception:
        _emit_checkpoint_lifecycle_event(
            emit,
            {
                "event": "cleanup_failed",
                "root": str(checkpoint_root),
                "deleted_steps": deleted_steps,
                "after": _checkpoint_directory_names(checkpoint_root),
                "released_bytes": sum(
                    candidate_bytes_by_step[str(step)] for step in deleted_steps
                ),
            },
        )
        raise

    after = _checkpoint_directory_names(checkpoint_root)
    released_bytes = sum(
        candidate_bytes_by_step[str(step)] for step in deleted_steps
    )
    _emit_checkpoint_lifecycle_event(
        emit,
        {
            "event": "after_cleanup",
            "root": str(checkpoint_root),
            "keep_steps": list(keep_steps),
            "deleted_steps": deleted_steps,
            "after": after,
            "released_bytes": released_bytes,
        },
    )
    return {
        "root": str(checkpoint_root),
        "complete_steps": complete_steps,
        "keep_steps": keep_steps,
        "delete_steps": delete_steps,
        "candidate_bytes": candidate_bytes,
        "before": tuple(before),
        "after": tuple(after),
        "released_bytes": released_bytes,
        "inspection": inspection,
    }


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
