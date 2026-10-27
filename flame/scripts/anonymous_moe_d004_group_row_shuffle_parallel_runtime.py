#!/usr/bin/env python3
"""Deterministic multi-process group-row shuffle with serial-script semantics."""

from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from d003_group_row_shuffle_runtime import (
    Fingerprint,
    Progress,
    UINT64_MASK,
    _json_log,
    _new_digest64,
    _parquet_files,
    _schema_columns,
    _stable_u64,
    _take_rows,
    _write_manifest,
)


@dataclass(frozen=True)
class FileTask:
    index: int
    path: str
    relative_path: str
    row_limit: int
    processed_bytes: int


@dataclass
class FileResult:
    index: int
    processed_rows: int
    processed_bytes: int
    fingerprint_xor64: int
    fingerprint_sum64: int
    fingerprint_bytes: bytes
    group_paths: dict[int, str]


@dataclass(frozen=True)
class GroupTask:
    order_index: int
    group: int
    source_paths: tuple[str, ...]
    split: str
    first_file_index: int


@dataclass
class GroupResult:
    order_index: int
    group: int
    split: str
    output_paths: list[str]
    output_rows: int
    fingerprint_xor64: int
    fingerprint_sum64: int
    fingerprint_bytes: bytes
    max_observed_row_group_rows: int


def _source_schema(files: list[Path]) -> pa.Schema:
    for path in files:
        parquet = pq.ParquetFile(path)
        if parquet.metadata.num_rows == 0:
            continue
        columns = _schema_columns(parquet.schema_arrow)
        return pa.schema([parquet.schema_arrow.field(name) for name in columns])
    raise RuntimeError("no readable rows found")


def _plan_file_tasks(
    input_root: Path,
    files: list[Path],
    *,
    max_input_rows: int | None,
    max_input_bytes: int | None,
) -> list[FileTask]:
    tasks: list[FileTask] = []
    planned_rows = 0
    planned_bytes = 0
    for path in files:
        if max_input_rows is not None and planned_rows >= max_input_rows:
            break
        if max_input_bytes is not None and planned_bytes >= max_input_bytes:
            break
        parquet = pq.ParquetFile(path)
        file_rows = parquet.metadata.num_rows
        if file_rows == 0:
            continue
        file_bytes = path.stat().st_size
        row_limit = file_rows
        if max_input_rows is not None:
            row_limit = min(row_limit, max_input_rows - planned_rows)
        if max_input_bytes is not None:
            remaining_bytes = max_input_bytes - planned_bytes
            if file_bytes > 0:
                rows_to_byte_limit = max(1, math.ceil(remaining_bytes * file_rows / file_bytes))
                row_limit = min(row_limit, rows_to_byte_limit)
        if row_limit <= 0:
            break
        processed_bytes = int(file_bytes * row_limit / file_rows)
        tasks.append(
            FileTask(
                index=len(tasks),
                path=str(path),
                relative_path=path.relative_to(input_root).as_posix(),
                row_limit=row_limit,
                processed_bytes=processed_bytes,
            )
        )
        planned_rows += row_limit
        planned_bytes += processed_bytes
    if not tasks:
        raise RuntimeError("no input rows selected")
    return tasks


def _flush_partition_buffer(
    group: int,
    buffers: dict[int, list[pa.Table]],
    buffer_rows: dict[int, int],
    writers: dict[int, pq.ParquetWriter],
    output_paths: dict[int, Path],
    schema: pa.Schema,
    *,
    flush_rows: int,
    final: bool,
) -> None:
    count = buffer_rows.get(group, 0)
    if count == 0 or (not final and count < flush_rows):
        return
    combined = pa.concat_tables(buffers[group], promote_options="none")
    offset = 0
    while combined.num_rows - offset >= flush_rows:
        piece = combined.slice(offset, flush_rows)
        writer = writers.get(group)
        if writer is None:
            writer = pq.ParquetWriter(output_paths[group], schema)
            writers[group] = writer
        writer.write_table(piece)
        offset += flush_rows
    remainder = combined.slice(offset)
    if final and remainder.num_rows:
        writer = writers.get(group)
        if writer is None:
            writer = pq.ParquetWriter(output_paths[group], schema)
            writers[group] = writer
        writer.write_table(remainder)
        remainder = remainder.slice(remainder.num_rows)
    buffers[group] = [remainder] if remainder.num_rows else []
    buffer_rows[group] = remainder.num_rows


def _partition_file(
    task: FileTask,
    schema: pa.Schema,
    temp_root: str,
    seed: int,
    num_groups: int,
    batch_size: int,
    temp_flush_rows: int,
) -> FileResult:
    private_root = Path(temp_root) / f"source_{task.index:06d}"
    private_root.mkdir(parents=True, exist_ok=False)
    output_paths = {group: private_root / f"group_{group:06d}.parquet" for group in range(num_groups)}
    writers: dict[int, pq.ParquetWriter] = {}
    buffers: dict[int, list[pa.Table]] = {}
    buffer_rows: dict[int, int] = {}
    group_paths: dict[int, str] = {}
    fingerprint_xor64 = 0
    fingerprint_sum64 = 0
    fingerprint_bytes = bytearray()
    processed_rows = 0
    source_row_base = 0
    parquet = pq.ParquetFile(task.path)
    columns = _schema_columns(parquet.schema_arrow)
    try:
        for batch in parquet.iter_batches(batch_size=batch_size, columns=columns, use_threads=True):
            remaining = task.row_limit - processed_rows
            if remaining <= 0:
                break
            table = pa.Table.from_batches([batch]).select(schema.names)
            if table.schema != schema:
                table = table.cast(schema)
            if table.num_rows > remaining:
                table = table.slice(0, remaining)
            ids = table.column("id").to_pylist() if "id" in schema.names else [None] * table.num_rows
            group_indices: dict[int, list[int]] = {}
            for offset, row_id in enumerate(ids):
                source_row_index = source_row_base + offset
                group_hash = _stable_u64(
                    task.relative_path,
                    source_row_index,
                    row_id if "id" in schema.names else "",
                    seed=seed,
                )
                if row_id is not None:
                    row_hash = _stable_u64("id", row_id, seed=0)
                else:
                    row_hash = _stable_u64("source", task.relative_path, source_row_index, seed=0)
                group = group_hash % num_groups
                group_indices.setdefault(group, []).append(offset)
                fingerprint_xor64 ^= row_hash
                fingerprint_sum64 = (fingerprint_sum64 + row_hash) & UINT64_MASK
                fingerprint_bytes.extend(row_hash.to_bytes(8, "little", signed=False))
            for group, indices in group_indices.items():
                selected = _take_rows(table, np.asarray(indices, dtype=np.int64))
                buffers.setdefault(group, []).append(selected)
                buffer_rows[group] = buffer_rows.get(group, 0) + selected.num_rows
                _flush_partition_buffer(
                    group,
                    buffers,
                    buffer_rows,
                    writers,
                    output_paths,
                    schema,
                    flush_rows=temp_flush_rows,
                    final=False,
                )
            processed_rows += table.num_rows
            source_row_base += table.num_rows
        for group in list(buffers):
            _flush_partition_buffer(
                group,
                buffers,
                buffer_rows,
                writers,
                output_paths,
                schema,
                flush_rows=temp_flush_rows,
                final=True,
            )
    finally:
        for writer in writers.values():
            writer.close()
    for group, path in output_paths.items():
        if path.exists():
            group_paths[group] = str(path)
    return FileResult(
        index=task.index,
        processed_rows=processed_rows,
        processed_bytes=task.processed_bytes,
        fingerprint_xor64=fingerprint_xor64,
        fingerprint_sum64=fingerprint_sum64,
        fingerprint_bytes=bytes(fingerprint_bytes),
        group_paths=group_paths,
    )


def _partition_parallel(
    tasks: list[FileTask],
    schema: pa.Schema,
    temp_root: Path,
    *,
    seed: int,
    num_groups: int,
    batch_size: int,
    temp_flush_rows: int,
    workers: int,
    progress: Progress,
) -> tuple[Fingerprint, dict[int, list[Path]], int, int]:
    temp_root.mkdir(parents=True, exist_ok=False)
    source_fp = Fingerprint()
    group_sources: dict[int, list[Path]] = {group: [] for group in range(num_groups)}
    in_flight: dict[Future[FileResult], int] = {}
    pending: dict[int, FileResult] = {}
    next_submit = 0
    next_reduce = 0
    completed_rows = 0
    completed_bytes = 0
    window = max(workers * 2, workers)

    with ProcessPoolExecutor(max_workers=workers) as executor:
        while next_submit < len(tasks) and next_submit < window:
            task = tasks[next_submit]
            future = executor.submit(
                _partition_file,
                task,
                schema,
                str(temp_root),
                seed,
                num_groups,
                batch_size,
                temp_flush_rows,
            )
            in_flight[future] = task.index
            next_submit += 1
        while in_flight:
            done, _ = wait(in_flight, return_when=FIRST_COMPLETED)
            for future in done:
                expected_index = in_flight.pop(future)
                result = future.result()
                if result.index != expected_index:
                    raise RuntimeError(f"file result index mismatch: {result.index} != {expected_index}")
                pending[result.index] = result
                completed_rows += result.processed_rows
                completed_bytes += result.processed_bytes
                progress.maybe_emit("partition_parallel", completed_rows, completed_bytes)
            while next_reduce in pending:
                result = pending.pop(next_reduce)
                source_fp.rows += result.processed_rows
                source_fp.xor64 ^= result.fingerprint_xor64
                source_fp.sum64 = (source_fp.sum64 + result.fingerprint_sum64) & UINT64_MASK
                source_fp.digest.update(result.fingerprint_bytes)
                for group, path in result.group_paths.items():
                    group_sources[group].append(Path(path))
                next_reduce += 1
            while next_submit < len(tasks) and next_submit < next_reduce + window:
                task = tasks[next_submit]
                future = executor.submit(
                    _partition_file,
                    task,
                    schema,
                    str(temp_root),
                    seed,
                    num_groups,
                    batch_size,
                    temp_flush_rows,
                )
                in_flight[future] = task.index
                next_submit += 1
    if pending or next_reduce != len(tasks):
        raise RuntimeError(f"ordered file reduction incomplete: reduced={next_reduce}, tasks={len(tasks)}")
    progress.maybe_emit("partition_parallel", completed_rows, completed_bytes, force=True)
    return source_fp, group_sources, completed_rows, completed_bytes


def _group_row_count(paths: list[Path]) -> int:
    return sum(pq.ParquetFile(path).metadata.num_rows for path in paths)


def _write_group(
    task: GroupTask,
    schema: pa.Schema,
    output_root: str,
    seed: int,
    rows_per_file: int,
    row_group_size: int,
) -> GroupResult:
    tables = [pq.read_table(path).select(schema.names) for path in task.source_paths]
    table = pa.concat_tables(tables, promote_options="none")
    row_order = np.random.default_rng(seed=_stable_u64("group-order", task.group, seed=seed)).permutation(
        table.num_rows
    )
    table = _take_rows(table, row_order)
    split_root = Path(output_root) / "parquet" / task.split
    output_paths: list[str] = []
    fingerprint_xor64 = 0
    fingerprint_sum64 = 0
    fingerprint_bytes = bytearray()
    max_observed_row_group_rows = 0
    for shard_index, start in enumerate(range(0, table.num_rows, rows_per_file)):
        shard = table.slice(start, rows_per_file)
        file_index = task.first_file_index + shard_index
        out = split_root / f"{task.split}_{file_index:06d}.parquet"
        pq.write_table(shard, out, row_group_size=row_group_size)
        output_paths.append(str(out))
        parquet = pq.ParquetFile(out)
        for row_group_index in range(parquet.num_row_groups):
            max_observed_row_group_rows = max(
                max_observed_row_group_rows,
                parquet.metadata.row_group(row_group_index).num_rows,
            )
        ids = shard.column("id").to_pylist() if "id" in schema.names else [None] * shard.num_rows
        for local_index, row_id in enumerate(ids):
            if row_id is not None:
                row_hash = _stable_u64("id", row_id, seed=0)
            else:
                row_hash = _stable_u64("output", out.relative_to(output_root).as_posix(), local_index, seed=0)
            fingerprint_xor64 ^= row_hash
            fingerprint_sum64 = (fingerprint_sum64 + row_hash) & UINT64_MASK
            fingerprint_bytes.extend(row_hash.to_bytes(8, "little", signed=False))
    return GroupResult(
        order_index=task.order_index,
        group=task.group,
        split=task.split,
        output_paths=output_paths,
        output_rows=table.num_rows,
        fingerprint_xor64=fingerprint_xor64,
        fingerprint_sum64=fingerprint_sum64,
        fingerprint_bytes=bytes(fingerprint_bytes),
        max_observed_row_group_rows=max_observed_row_group_rows,
    )


def _group_tasks(
    group_sources: dict[int, list[Path]],
    *,
    seed: int,
    num_groups: int,
    validation_group_count: int,
    rows_per_file: int,
) -> tuple[list[GroupTask], list[int]]:
    order = [int(group) for group in np.random.default_rng(seed=seed).permutation(num_groups)]
    validation_groups = set(order[:validation_group_count])
    file_counters = {"train": 0, "validation": 0}
    tasks: list[GroupTask] = []
    for group in order:
        paths = group_sources[group]
        if not paths:
            continue
        rows = _group_row_count(paths)
        if rows == 0:
            continue
        split = "validation" if group in validation_groups else "train"
        first_file_index = file_counters[split]
        file_counters[split] += math.ceil(rows / rows_per_file)
        tasks.append(
            GroupTask(
                order_index=len(tasks),
                group=group,
                source_paths=tuple(str(path) for path in paths),
                split=split,
                first_file_index=first_file_index,
            )
        )
    return tasks, sorted(validation_groups)


def _write_final_parallel(
    group_sources: dict[int, list[Path]],
    output_root: Path,
    schema: pa.Schema,
    *,
    seed: int,
    num_groups: int,
    validation_group_count: int,
    rows_per_file: int,
    row_group_size: int,
    workers: int,
    processed_rows: int,
    progress_interval_s: float,
) -> tuple[Fingerprint, list[Path], list[Path], dict[str, object]]:
    train_root = output_root / "parquet" / "train"
    validation_root = output_root / "parquet" / "validation"
    train_root.mkdir(parents=True, exist_ok=False)
    validation_root.mkdir(parents=True, exist_ok=False)
    tasks, validation_groups = _group_tasks(
        group_sources,
        seed=seed,
        num_groups=num_groups,
        validation_group_count=validation_group_count,
        rows_per_file=rows_per_file,
    )
    output_fp = Fingerprint()
    order_digest = _new_digest64()
    train_files: list[Path] = []
    validation_files: list[Path] = []
    max_observed_row_group_rows = 0
    completed_rows = 0
    progress = Progress(
        total_bytes=max(processed_rows, 1),
        total_rows=processed_rows,
        interval_s=progress_interval_s,
    )
    in_flight: dict[Future[GroupResult], int] = {}
    pending: dict[int, GroupResult] = {}
    next_submit = 0
    next_reduce = 0
    window = max(workers * 2, workers)

    with ProcessPoolExecutor(max_workers=workers) as executor:
        while next_submit < len(tasks) and next_submit < window:
            task = tasks[next_submit]
            future = executor.submit(
                _write_group,
                task,
                schema,
                str(output_root),
                seed,
                rows_per_file,
                row_group_size,
            )
            in_flight[future] = task.order_index
            next_submit += 1
        while in_flight:
            done, _ = wait(in_flight, return_when=FIRST_COMPLETED)
            for future in done:
                expected_index = in_flight.pop(future)
                result = future.result()
                if result.order_index != expected_index:
                    raise RuntimeError(f"group result index mismatch: {result.order_index} != {expected_index}")
                pending[result.order_index] = result
                completed_rows += result.output_rows
                progress.maybe_emit("write_final_parallel", completed_rows, completed_rows)
            while next_reduce in pending:
                result = pending.pop(next_reduce)
                output_fp.rows += result.output_rows
                output_fp.xor64 ^= result.fingerprint_xor64
                output_fp.sum64 = (output_fp.sum64 + result.fingerprint_sum64) & UINT64_MASK
                output_fp.digest.update(result.fingerprint_bytes)
                order_digest.update(result.fingerprint_bytes)
                destination = validation_files if result.split == "validation" else train_files
                destination.extend(Path(path) for path in result.output_paths)
                max_observed_row_group_rows = max(
                    max_observed_row_group_rows,
                    result.max_observed_row_group_rows,
                )
                next_reduce += 1
            while next_submit < len(tasks) and next_submit < next_reduce + window:
                task = tasks[next_submit]
                future = executor.submit(
                    _write_group,
                    task,
                    schema,
                    str(output_root),
                    seed,
                    rows_per_file,
                    row_group_size,
                )
                in_flight[future] = task.order_index
                next_submit += 1
    if pending or next_reduce != len(tasks):
        raise RuntimeError(f"ordered group reduction incomplete: reduced={next_reduce}, tasks={len(tasks)}")
    progress.maybe_emit("write_final_parallel", completed_rows, completed_rows, force=True)
    stats = {
        "max_observed_row_group_rows": max_observed_row_group_rows,
        "validation_groups": validation_groups,
        "output_order_digest64": order_digest.hexdigest(),
    }
    return output_fp, train_files, validation_files, stats


def convert(args: argparse.Namespace) -> dict[str, object]:
    input_root = Path(args.input_root).resolve()
    output_root = Path(args.output_root).resolve()
    if output_root.exists():
        raise FileExistsError(f"output root exists: {output_root}")
    files = _parquet_files(input_root)
    schema = _source_schema(files)
    tasks = _plan_file_tasks(
        input_root,
        files,
        max_input_rows=args.max_input_rows,
        max_input_bytes=args.max_input_bytes,
    )
    planned_rows = sum(task.row_limit for task in tasks)
    planned_bytes = sum(task.processed_bytes for task in tasks)
    output_root.mkdir(parents=True, exist_ok=False)
    start = time.time()
    partition_progress = Progress(
        total_bytes=max(planned_bytes, 1),
        total_rows=planned_rows,
        interval_s=args.progress_interval_s,
        accepted_pilot_bps=args.accepted_pilot_bytes_per_sec,
    )
    source_fp, group_sources, processed_rows, processed_bytes = _partition_parallel(
        tasks,
        schema,
        output_root / "_tmp_groups_parallel",
        seed=args.seed,
        num_groups=args.num_groups,
        batch_size=args.batch_size,
        temp_flush_rows=args.temp_flush_rows,
        workers=args.workers,
        progress=partition_progress,
    )
    output_fp, train_files, validation_files, final_stats = _write_final_parallel(
        group_sources,
        output_root,
        schema,
        seed=args.seed,
        num_groups=args.num_groups,
        validation_group_count=args.validation_group_count,
        rows_per_file=args.rows_per_file,
        row_group_size=args.row_group_size,
        workers=args.group_workers,
        processed_rows=processed_rows,
        progress_interval_s=args.progress_interval_s,
    )
    elapsed = max(time.time() - start, 1e-9)
    train_manifest = _write_manifest(output_root, "training_files.txt", train_files)
    validation_manifest = _write_manifest(output_root, "validation_files.txt", validation_files)
    manifest_digest = _new_digest64()
    for path in train_files + validation_files:
        manifest_digest.update(path.relative_to(output_root).as_posix().encode())
        manifest_digest.update(b"\n")
    metadata = {
        "input_root": "external-input",
        "output_root": ".",
        "seed": args.seed,
        "num_groups": args.num_groups,
        "validation_group_count": args.validation_group_count,
        "batch_size": args.batch_size,
        "temp_flush_rows": args.temp_flush_rows,
        "rows_per_file": args.rows_per_file,
        "row_group_size": args.row_group_size,
        "partition_workers": args.workers,
        "group_workers": args.group_workers,
        "processed_rows": processed_rows,
        "processed_bytes": processed_bytes,
        "elapsed_s": elapsed,
        "rows_per_s": processed_rows / elapsed,
        "bytes_per_s": processed_bytes / elapsed,
        "source_fingerprint": source_fp.to_json(),
        "output_fingerprint": output_fp.to_json(),
        "train_manifest": train_manifest.relative_to(output_root).as_posix(),
        "validation_manifest": validation_manifest.relative_to(output_root).as_posix(),
        "train_files": len(train_files),
        "validation_files": len(validation_files),
        "manifest_digest64": manifest_digest.hexdigest(),
        **final_stats,
    }
    if output_fp.rows != source_fp.rows:
        raise RuntimeError(f"row-count mismatch: source {source_fp.rows}, output {output_fp.rows}")
    if output_fp.xor64 != source_fp.xor64 or output_fp.sum64 != source_fp.sum64:
        raise RuntimeError(
            "fingerprint mismatch: "
            f"source xor/sum={source_fp.xor64:016x}/{source_fp.sum64:016x}, "
            f"output xor/sum={output_fp.xor64:016x}/{output_fp.sum64:016x}"
        )
    metadata_path = output_root / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _json_log("complete", metadata_path=metadata_path.name, **metadata)
    return metadata


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="Persistent JSON preprocessing configuration")
    return parser


def main(argv: list[str] | None = None) -> int:
    config_path = build_parser().parse_args(argv).config
    args = argparse.Namespace(**json.loads(config_path.read_text(encoding="utf-8")))
    if args.num_groups <= 1:
        raise ValueError("--num-groups must be > 1")
    if not (0 <= args.validation_group_count < args.num_groups):
        raise ValueError("--validation-group-count must be in [0, num_groups)")
    if args.batch_size <= 0 or args.temp_flush_rows <= 0:
        raise ValueError("--batch-size and --temp-flush-rows must be positive")
    if args.row_group_size <= 0 or args.rows_per_file <= 0:
        raise ValueError("--row-group-size and --rows-per-file must be positive")
    if args.workers <= 0 or args.group_workers <= 0:
        raise ValueError("--workers and --group-workers must be positive")
    convert(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
