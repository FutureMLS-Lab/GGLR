#!/usr/bin/env python3
import argparse
import concurrent.futures
import json
import os
import random
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path


REPO = "nvidia/Nemotron-CC-v2"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download a raw prefix or verified continuation from a persistent JSON config."
    )
    parser.add_argument("config", type=Path)
    config_path = parser.parse_args().config
    args = argparse.Namespace(**json.loads(config_path.read_text(encoding="utf-8")))
    args.old_root = Path(args.old_root) if args.old_root is not None else None
    args.output_root = Path(args.output_root)
    return args


def fetch_parquet_files() -> list[dict]:
    headers = {"User-Agent": "nemotron-cc-v2-d004-continuation/1.0"}
    token = os.environ.get("HF_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(
        f"https://huggingface.co/api/datasets/{REPO}?blobs=true",
        headers=headers,
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        metadata = json.load(response)

    files = []
    for sibling in metadata.get("siblings", []):
        path = sibling.get("rfilename") or ""
        size = sibling.get("size")
        if path.endswith(".parquet") and isinstance(size, int):
            files.append({"path": path, "size": size, "top": path.split("/", 1)[0]})
    if len({item["path"] for item in files}) != len(files):
        raise RuntimeError("official upstream list contains duplicate parquet paths")
    return files


def read_old_manifest(path: Path) -> list[dict]:
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not records:
        raise RuntimeError(f"empty old manifest: {path}")
    if len({item["path"] for item in records}) != len(records):
        raise RuntimeError("old manifest contains duplicate paths")
    return records


def select_continuation(
    files: list[dict], old: list[dict], seed: int, target_bytes: int
) -> list[dict]:
    random.Random(seed).shuffle(files)
    old_identity = [(item["path"], item["size"]) for item in old]
    replayed = [(item["path"], item["size"]) for item in files[: len(old)]]
    if replayed != old_identity:
        mismatch = next(
            (index for index, pair in enumerate(zip(replayed, old_identity)) if pair[0] != pair[1]),
            min(len(replayed), len(old_identity)),
        )
        raise RuntimeError(f"old random sequence replay mismatch at index {mismatch}")

    selected = []
    selected_bytes = 0
    for item in files[len(old) :]:
        selected.append(item)
        selected_bytes += item["size"]
        if selected_bytes >= target_bytes:
            break
    if selected_bytes < target_bytes:
        raise RuntimeError("upstream continuation is smaller than target bytes")

    old_paths = {item["path"] for item in old}
    new_paths = {item["path"] for item in selected}
    overlap = sorted(old_paths & new_paths)
    if overlap:
        raise RuntimeError(f"old/new path overlap: {overlap[0]}")
    if len(new_paths) != len(selected):
        raise RuntimeError("continuation contains duplicate paths")
    return selected


def main() -> int:
    args = parse_args()
    if args.output_root.exists():
        raise RuntimeError(f"create-only output already exists: {args.output_root}")

    old = read_old_manifest(args.old_root / "manifest.jsonl") if args.old_root is not None else []
    files = fetch_parquet_files()
    selected = []
    for _ in range(args.segment_count):
        selected.extend(select_continuation(list(files), old + selected, args.seed, args.target_bytes))
    selected_bytes = sum(item["size"] for item in selected)

    args.output_root.mkdir(parents=True)
    manifest_path = args.output_root / "manifest.jsonl"
    status_path = args.output_root / "download_status.jsonl"
    summary = {
        "repo": REPO,
        "selection": "seeded whole-file prefix" if not old else "verified seeded continuation",
        "upstream_revision": "main (not immutable)",
        "seed": args.seed,
        "old_manifest": "previous-segment/manifest.jsonl" if old else None,
        "old_files_verified": len(old),
        "continuation_start_index": len(old),
        "target_bytes": args.target_bytes,
        "segment_count": args.segment_count,
        "selected_bytes": selected_bytes,
        "selected_files": len(selected),
        "workers": args.workers,
        "output_root": ".",
    }
    with manifest_path.open("w", encoding="utf-8") as stream:
        for offset, item in enumerate(selected):
            record = dict(item)
            record["index"] = len(old) + offset
            record["repo"] = REPO
            record["url"] = (
                f"https://huggingface.co/datasets/{REPO}/resolve/main/"
                + urllib.parse.quote(item["path"], safe="/")
            )
            stream.write(json.dumps(record, ensure_ascii=True) + "\n")
    (args.output_root / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )

    headers = {"User-Agent": "nemotron-cc-v2-d004-continuation/1.0"}
    token = os.environ.get("HF_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"

    def download_one(item: dict) -> dict:
        destination = args.output_root / item["path"]
        partial = Path(str(destination) + ".part")
        destination.parent.mkdir(parents=True, exist_ok=True)
        url = (
            f"https://huggingface.co/datasets/{REPO}/resolve/main/"
            + urllib.parse.quote(item["path"], safe="/")
        )
        started = time.time()
        last_error = None
        for attempt in range(1, 5):
            try:
                if partial.exists():
                    partial.unlink()
                request = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as stream:
                    while chunk := response.read(1024 * 1024):
                        stream.write(chunk)
                downloaded = partial.stat().st_size
                if downloaded != item["size"]:
                    raise RuntimeError(
                        f"size mismatch got={downloaded} expected={item['size']}"
                    )
                partial.replace(destination)
                return {
                    "path": item["path"],
                    "status": "downloaded",
                    "bytes": downloaded,
                    "seconds": round(time.time() - started, 2),
                    "attempt": attempt,
                }
            except Exception as error:
                last_error = f"{type(error).__name__}: {error}"
                if partial.exists():
                    partial.unlink()
                time.sleep(min(20, 2**attempt))
        return {
            "path": item["path"],
            "status": "failed",
            "bytes": 0,
            "seconds": round(time.time() - started, 2),
            "error": last_error,
        }

    completed_bytes = 0
    failures = []
    started = time.time()
    last_print = 0.0
    with status_path.open("w", encoding="utf-8") as status_stream:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(download_one, item) for item in selected]
            for completed, future in enumerate(concurrent.futures.as_completed(futures), 1):
                record = future.result()
                if record["status"] == "downloaded":
                    completed_bytes += record["bytes"]
                else:
                    failures.append(record)
                status_stream.write(json.dumps(record, ensure_ascii=True) + "\n")
                status_stream.flush()
                now = time.time()
                if now - last_print >= 10 or completed == len(selected):
                    elapsed = now - started
                    rate = completed_bytes / elapsed if elapsed else 0.0
                    print(
                        f"PROGRESS files={completed}/{len(selected)} bytes={completed_bytes} "
                        f"failed={len(failures)} elapsed={elapsed:.1f}s rate_MBps={rate / 1e6:.1f}",
                        flush=True,
                    )
                    last_print = now

    final = dict(summary)
    final.update(
        {
            "downloaded_bytes": completed_bytes,
            "failed_files": len(failures),
            "elapsed_seconds": round(time.time() - started, 2),
        }
    )
    (args.output_root / "final_status.json").write_text(
        json.dumps(final, indent=2, sort_keys=True), encoding="utf-8"
    )
    if failures:
        return 2
    print("DONE " + json.dumps(final, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
