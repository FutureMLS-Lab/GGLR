#!/usr/bin/env python3
"""Deterministic offline group-row shuffle for D003 parquet data."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


UINT64_MASK = (1 << 64) - 1


def _new_digest64() -> "hashlib._Hash":
    return hashlib.blake2b(digest_size=8)


def _stable_u64(*parts: object, seed: int) -> int:
    h = _new_digest64()
    h.update(seed.to_bytes(8, "little", signed=True))
    for part in parts:
        h.update(str(part).encode("utf-8", errors="surrogateescape"))
        h.update(b"\0")
    return int.from_bytes(h.digest(), "little", signed=False)


def _row_identity_hash(row: dict[str, object], rel_path: str, row_index: int) -> int:
    row_id = row.get("id")
    if row_id is not None:
        return _stable_u64("id", row_id, seed=0)
    return _stable_u64("source", rel_path, row_index, seed=0)


def _json_log(event: str, **payload: object) -> None:
    record = {"event": event, "time": time.time(), **payload}
    print(json.dumps(record, sort_keys=True), flush=True)


def _parquet_files(root: Path) -> list[Path]:
    files = sorted(root.rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no parquet files found under {root}")
    return files


def _schema_columns(schema: pa.Schema) -> list[str]:
    wanted = [name for name in ("id", "text", "metadata") if name in schema.names]
    if "text" not in wanted:
        raise ValueError("D003 shuffle requires a 'text' column")
    return wanted


def _take_rows(table: pa.Table, indices: np.ndarray) -> pa.Table:
    return table.take(pa.array(indices.astype(np.int64, copy=False)))


def _table_from_rows(schema: pa.Schema, rows: list[dict[str, object]]) -> pa.Table:
    if not rows:
        return pa.Table.from_arrays([pa.array([], type=schema.field(i).type) for i in range(len(schema))], schema=schema)
    arrays = []
    for field in schema:
        arrays.append(pa.array([row[field.name] for row in rows], type=field.type))
    return pa.Table.from_arrays(arrays, schema=schema)


@dataclass
class Fingerprint:
    rows: int = 0
    xor64: int = 0
    sum64: int = 0
    digest: "hashlib._Hash" = field(default_factory=_new_digest64)

    def add_hash(self, value: int) -> None:
        value &= UINT64_MASK
        self.rows += 1
        self.xor64 ^= value
        self.sum64 = (self.sum64 + value) & UINT64_MASK
        self.digest.update(value.to_bytes(8, "little", signed=False))

    def to_json(self) -> dict[str, object]:
        return {
            "rows": self.rows,
            "xor64": f"{self.xor64:016x}",
            "sum64": f"{self.sum64:016x}",
            "digest64": self.digest.hexdigest(),
        }


@dataclass
class Progress:
    total_bytes: int
    total_rows: int | None
    interval_s: float
    accepted_pilot_bps: float | None = None
    min_pilot_fraction: float = 0.25
    start: float = field(default_factory=time.time)
    last_emit: float = field(default_factory=time.time)
    last_rows: int = 0
    last_bytes: int = 0
    stalled_intervals: int = 0
    low_throughput_intervals: int = 0
    emitted_once: bool = False

    def maybe_emit(self, phase: str, processed_rows: int, processed_bytes: int, force: bool = False) -> None:
        now = time.time()
        if not force and now - self.last_emit < self.interval_s:
            return
        elapsed = max(now - self.start, 1e-9)
        rows_per_s = processed_rows / elapsed
        bytes_per_s = processed_bytes / elapsed
        remaining_bytes = max(self.total_bytes - processed_bytes, 0)
        eta_s = remaining_bytes / bytes_per_s if bytes_per_s > 0 else math.inf
        if not math.isfinite(eta_s) or eta_s < 0:
            raise RuntimeError(f"invalid ETA for {phase}: {eta_s}")
        if self.emitted_once and processed_rows == self.last_rows and processed_bytes == self.last_bytes:
            self.stalled_intervals += 1
        else:
            self.stalled_intervals = 0
        if self.stalled_intervals >= 2:
            raise RuntimeError(f"progress stalled for two intervals during {phase}")
        if self.accepted_pilot_bps is not None:
            threshold = self.accepted_pilot_bps * self.min_pilot_fraction
            if bytes_per_s < threshold:
                self.low_throughput_intervals += 1
            else:
                self.low_throughput_intervals = 0
            if self.low_throughput_intervals >= 2:
                raise RuntimeError(
                    f"throughput {bytes_per_s:.3f} B/s below {self.min_pilot_fraction:.2f} "
                    f"of accepted pilot {self.accepted_pilot_bps:.3f} B/s for two intervals"
                )
        percent = (min(processed_bytes, self.total_bytes) / self.total_bytes * 100.0) if self.total_bytes else None
        _json_log(
            "progress",
            phase=phase,
            processed_rows=processed_rows,
            processed_bytes=processed_bytes,
            elapsed_s=elapsed,
            rows_per_s=rows_per_s,
            bytes_per_s=bytes_per_s,
            percent=percent,
            eta_s=eta_s,
        )
        self.last_emit = now
        self.last_rows = processed_rows
        self.last_bytes = processed_bytes
        self.emitted_once = True


def _flush_group(group: int, rows: list[dict[str, object]], schema: pa.Schema, temp_root: Path, counters: dict[int, int]) -> None:
    if not rows:
        return
    group_dir = temp_root / f"group_{group:06d}"
    group_dir.mkdir(parents=True, exist_ok=True)
    chunk_idx = counters.get(group, 0)
    out = group_dir / f"chunk_{chunk_idx:06d}.parquet"
    pq.write_table(_table_from_rows(schema, rows), out)
    counters[group] = chunk_idx + 1
    rows.clear()


def partition_to_groups(
    input_root: Path,
    temp_root: Path,
    *,
    seed: int,
    num_groups: int,
    batch_size: int,
    temp_flush_rows: int,
    max_input_rows: int | None,
    max_input_bytes: int | None,
    progress: Progress,
) -> tuple[pa.Schema, Fingerprint, int, int]:
    files = _parquet_files(input_root)
    temp_root.mkdir(parents=True, exist_ok=True)
    buffers: dict[int, list[dict[str, object]]] = {}
    counters: dict[int, int] = {}
    source_fp = Fingerprint()
    source_schema: pa.Schema | None = None
    processed_rows = 0
    processed_bytes = 0

    for path in files:
        file_bytes = path.stat().st_size
        if max_input_bytes is not None and processed_bytes >= max_input_bytes:
            break
        rel = path.relative_to(input_root).as_posix()
        parquet = pq.ParquetFile(path)
        file_rows = max(parquet.metadata.num_rows, 1)
        file_processed_rows = 0
        columns = _schema_columns(parquet.schema_arrow)
        if source_schema is None:
            source_schema = pa.schema([parquet.schema_arrow.field(name) for name in columns])
        source_row_base = 0
        for batch in parquet.iter_batches(batch_size=batch_size, columns=columns, use_threads=True):
            table = pa.Table.from_batches([batch]).select(source_schema.names)
            rows = table.to_pylist()
            for offset, row in enumerate(rows):
                if max_input_rows is not None and processed_rows >= max_input_rows:
                    break
                source_row_index = source_row_base + offset
                group_hash = _stable_u64(rel, source_row_index, row.get("id", ""), seed=seed)
                row_hash = _row_identity_hash(row, rel, source_row_index)
                group = group_hash % num_groups
                source_fp.add_hash(row_hash)
                buffers.setdefault(group, []).append(row)
                if len(buffers[group]) >= temp_flush_rows:
                    _flush_group(group, buffers[group], source_schema, temp_root, counters)
                processed_rows += 1
                file_processed_rows += 1
                current_bytes = processed_bytes + int(file_bytes * file_processed_rows / file_rows)
                if max_input_bytes is not None and current_bytes >= max_input_bytes:
                    break
            source_row_base += table.num_rows
            current_bytes = processed_bytes + int(file_bytes * file_processed_rows / file_rows)
            progress.maybe_emit("partition", processed_rows, current_bytes)
            if max_input_bytes is not None and current_bytes >= max_input_bytes:
                break
            if max_input_rows is not None and processed_rows >= max_input_rows:
                break
        processed_bytes += int(file_bytes * file_processed_rows / file_rows)
        progress.maybe_emit("partition", processed_rows, processed_bytes, force=True)
    if source_schema is None:
        raise RuntimeError("no readable rows found")
    for group, rows in list(buffers.items()):
        _flush_group(group, rows, source_schema, temp_root, counters)
    return source_schema, source_fp, processed_rows, processed_bytes


def _read_group_table(group_dir: Path, schema: pa.Schema) -> pa.Table:
    tables = [pq.read_table(path).select(schema.names) for path in sorted(group_dir.glob("*.parquet"))]
    if not tables:
        return pa.Table.from_arrays([pa.array([], type=field.type) for field in schema], schema=schema)
    return pa.concat_tables(tables, promote_options="none")


def write_final_dataset(
    temp_root: Path,
    output_root: Path,
    schema: pa.Schema,
    *,
    seed: int,
    num_groups: int,
    validation_group_count: int,
    rows_per_file: int,
    row_group_size: int,
    progress: Progress,
) -> tuple[Fingerprint, list[Path], list[Path], dict[str, object]]:
    final_root = output_root / "parquet"
    train_root = final_root / "train"
    val_root = final_root / "validation"
    train_root.mkdir(parents=True, exist_ok=True)
    val_root.mkdir(parents=True, exist_ok=True)
    order = list(np.random.default_rng(seed=seed).permutation(num_groups))
    validation_groups = set(order[:validation_group_count])
    output_fp = Fingerprint()
    order_digest = _new_digest64()
    train_files: list[Path] = []
    val_files: list[Path] = []
    output_rows = 0
    max_observed_row_group_rows = 0
    file_counters = {"train": 0, "validation": 0}

    for group in order:
        group_dir = temp_root / f"group_{int(group):06d}"
        if not group_dir.exists():
            continue
        table = _read_group_table(group_dir, schema)
        if table.num_rows == 0:
            continue
        row_order = np.random.default_rng(seed=_stable_u64("group-order", int(group), seed=seed)).permutation(table.num_rows)
        table = _take_rows(table, row_order)
        split = "validation" if int(group) in validation_groups else "train"
        root = val_root if split == "validation" else train_root
        manifest = val_files if split == "validation" else train_files
        for start in range(0, table.num_rows, rows_per_file):
            shard = table.slice(start, rows_per_file)
            file_idx = file_counters[split]
            file_counters[split] += 1
            out = root / f"{split}_{file_idx:06d}.parquet"
            pq.write_table(shard, out, row_group_size=row_group_size)
            manifest.append(out)
            pf = pq.ParquetFile(out)
            for rg_idx in range(pf.num_row_groups):
                max_observed_row_group_rows = max(max_observed_row_group_rows, pf.metadata.row_group(rg_idx).num_rows)
            ids = shard.column("id").to_pylist() if "id" in shard.schema.names else [None] * shard.num_rows
            for local_idx, row_id in enumerate(ids):
                row_hash = _stable_u64("id", row_id, seed=0) if row_id is not None else _stable_u64(
                    "output", out.relative_to(output_root).as_posix(), local_idx, seed=0
                )
                output_fp.add_hash(row_hash)
                order_digest.update(row_hash.to_bytes(8, "little", signed=False))
            output_rows += shard.num_rows
            progress.maybe_emit("write_final", output_rows, output_rows, force=False)
    stats = {
        "max_observed_row_group_rows": max_observed_row_group_rows,
        "validation_groups": sorted(int(g) for g in validation_groups),
        "output_order_digest64": order_digest.hexdigest(),
    }
    return output_fp, train_files, val_files, stats


def _write_manifest(output_root: Path, name: str, files: Iterable[Path]) -> Path:
    manifest_path = output_root / name
    with manifest_path.open("w", encoding="utf-8") as f:
        for path in files:
            f.write(path.relative_to(output_root).as_posix() + "\n")
    return manifest_path


def convert(args: argparse.Namespace) -> dict[str, object]:
    input_root = Path(args.input_root).resolve()
    output_root = Path(args.output_root).resolve()
    temp_root = output_root / "_tmp_groups"
    if output_root.exists():
        if not args.overwrite:
            raise FileExistsError(f"output root exists: {output_root}")
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True)
    files = _parquet_files(input_root)
    total_bytes = sum(path.stat().st_size for path in files)
    planned_bytes = min(total_bytes, args.max_input_bytes) if args.max_input_bytes else total_bytes
    progress = Progress(
        total_bytes=planned_bytes,
        total_rows=args.max_input_rows,
        interval_s=args.progress_interval_s,
        accepted_pilot_bps=args.accepted_pilot_bytes_per_sec,
    )
    start = time.time()
    schema, source_fp, processed_rows, processed_bytes = partition_to_groups(
        input_root,
        temp_root,
        seed=args.seed,
        num_groups=args.num_groups,
        batch_size=args.batch_size,
        temp_flush_rows=args.temp_flush_rows,
        max_input_rows=args.max_input_rows,
        max_input_bytes=args.max_input_bytes,
        progress=progress,
    )
    write_progress = Progress(total_bytes=max(processed_rows, 1), total_rows=processed_rows, interval_s=args.progress_interval_s)
    output_fp, train_files, val_files, final_stats = write_final_dataset(
        temp_root,
        output_root,
        schema,
        seed=args.seed,
        num_groups=args.num_groups,
        validation_group_count=args.validation_group_count,
        rows_per_file=args.rows_per_file,
        row_group_size=args.row_group_size,
        progress=write_progress,
    )
    elapsed = max(time.time() - start, 1e-9)
    train_manifest = _write_manifest(output_root, "training_files.txt", train_files)
    val_manifest = _write_manifest(output_root, "validation_files.txt", val_files)
    manifest_digest = _new_digest64()
    for path in train_files + val_files:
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
        "processed_rows": processed_rows,
        "processed_bytes": processed_bytes,
        "elapsed_s": elapsed,
        "rows_per_s": processed_rows / elapsed,
        "bytes_per_s": processed_bytes / elapsed,
        "source_fingerprint": source_fp.to_json(),
        "output_fingerprint": output_fp.to_json(),
        "train_manifest": train_manifest.relative_to(output_root).as_posix(),
        "validation_manifest": val_manifest.relative_to(output_root).as_posix(),
        "train_files": len(train_files),
        "validation_files": len(val_files),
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
    parser.add_argument("--input-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-groups", type=int, default=64)
    parser.add_argument("--validation-group-count", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=65536)
    parser.add_argument("--temp-flush-rows", type=int, default=8192)
    parser.add_argument("--rows-per-file", type=int, default=65536)
    parser.add_argument("--row-group-size", type=int, default=8192)
    parser.add_argument("--max-input-rows", type=int, default=None)
    parser.add_argument("--max-input-bytes", type=int, default=None)
    parser.add_argument("--progress-interval-s", type=float, default=30.0)
    parser.add_argument("--accepted-pilot-bytes-per-sec", type=float, default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.num_groups <= 1:
        raise ValueError("--num-groups must be > 1")
    if not (0 <= args.validation_group_count < args.num_groups):
        raise ValueError("--validation-group-count must be in [0, num_groups)")
    if args.row_group_size <= 0 or args.rows_per_file <= 0:
        raise ValueError("--row-group-size and --rows-per-file must be positive")
    convert(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
