"""D003 provenance helpers derived from the canonical token-stream contract."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import itertools
from contextvars import ContextVar
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch

from flame.data import CanonicalGlobalParquetTokenStream


_CURRENT_BATCH_PROVENANCE: ContextVar[dict[str, Any] | None] = ContextVar(
    "checkpoint_metric_batch_provenance", default=None
)


def current_batch_provenance() -> dict[str, Any] | None:
    return _CURRENT_BATCH_PROVENANCE.get()


class ProvenanceCollator:
    def __init__(self, canonical_collator: Any) -> None:
        self.canonical_collator = canonical_collator

    def __call__(self, examples: list[Mapping[str, Any]]) -> dict[str, Any]:
        canonical_examples = [{"input_ids": example["input_ids"]} for example in examples]
        batch = self.canonical_collator(canonical_examples)
        batch["checkpoint_metric_provenance"] = {
            "category": [list(example["category"]) for example in examples],
            "document_id": [list(example["document_id"]) for example in examples],
            "original_document_length": [
                list(example["original_document_length"]) for example in examples
            ],
            "global_sequence_id": [int(example["global_sequence_id"]) for example in examples],
            "token_id": [list(map(int, example["input_ids"])) for example in examples],
        }
        return batch


class ProvenanceDataLoaderProxy:
    def __init__(self, loader: Any, collator: Any, max_batch_size: int) -> None:
        self.loader = loader
        self.collator = collator
        self.max_batch_size = int(max_batch_size)
        if self.max_batch_size <= 0:
            raise ValueError("equal-step validation batch size must be positive")

    def __iter__(self):
        token = _CURRENT_BATCH_PROVENANCE.set(None)
        iterator = iter(self.loader)
        buffered: list[Mapping[str, Any]] = []
        exhausted = False
        try:
            while True:
                local_error: str | None = None
                try:
                    while len(buffered) <= self.max_batch_size and not exhausted:
                        try:
                            buffered.append(next(iterator))
                        except StopIteration:
                            exhausted = True
                except Exception as error:
                    local_error = f"{type(error).__name__}: {error}"
                status = {
                    "error": local_error,
                    "buffered": len(buffered),
                    "can_emit_full": len(buffered) > self.max_batch_size,
                    "exhausted": exhausted,
                }
                statuses = [status]
                if torch.distributed.is_available() and torch.distributed.is_initialized():
                    statuses = [None] * torch.distributed.get_world_size()
                    torch.distributed.all_gather_object(statuses, status)
                errors = [record["error"] for record in statuses if record["error"]]
                if errors:
                    raise RuntimeError(
                        "canonical validation loader failed before equal-step forward: "
                        + errors[0]
                    )
                counts = [int(record["buffered"]) for record in statuses]
                if not any(counts):
                    break
                if any(count <= 0 for count in counts):
                    raise RuntimeError(
                        "canonical validation population cannot provide a nonempty shard "
                        "for every rank"
                    )
                if any(bool(record["can_emit_full"]) for record in statuses):
                    take = min(self.max_batch_size, len(buffered) - 1)
                else:
                    take = len(buffered)
                if take <= 0:
                    raise RuntimeError(
                        "equal-step validation schedule cannot retain a nonempty final shard"
                    )
                examples = buffered[:take]
                del buffered[:take]
                batch = self.collator(examples)
                provenance = batch.pop("checkpoint_metric_provenance")
                _CURRENT_BATCH_PROVENANCE.set(provenance)
                yield batch
        finally:
            _CURRENT_BATCH_PROVENANCE.reset(token)

    def __len__(self) -> int:
        raise TypeError("equal-step validation loader length is determined by exhaustion")

    def state_dict(self):
        return self.loader.state_dict()

    def load_state_dict(self, state_dict):
        return self.loader.load_state_dict(state_dict)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.loader, name)


def _single_example(examples: list[Mapping[str, Any]]) -> Mapping[str, Any]:
    if len(examples) != 1:
        raise ValueError("single-example loader received a non-unit batch")
    return examples[0]


def build_checkpoint_metric_dataloader(
    dataset_root: str,
    tokenizer: Any,
    rank: int,
    world_size: int,
    batch_size: int,
    seq_len: int,
    context_len: int | None = None,
    data_files: Any = None,
    tokenizer_path: str | None = None,
    seed: int = 42,
    num_workers: int = 2,
    prefetch_factor: int = 2,
    pin_memory: bool = False,
    persistent_workers: bool = False,
    snapshot_every_n_steps: int | None = 1,
    runtime_shuffle: bool = True,
    resume_from_environment: bool = True,
    global_input_token_budget: int | None = None,
):
    """Build the canonical loader with a checked metadata-only extension."""
    from flame.data import (
        DataCollatorForLanguageModeling,
        ParallelAwareDataLoader,
        resolve_canonical_parquet_files,
    )
    from transformers import LlamaTokenizerFast

    parquet_files = resolve_canonical_parquet_files(dataset_root, data_files)
    if tokenizer_path:
        tokenizer = LlamaTokenizerFast.from_pretrained(tokenizer_path)
    if resume_from_environment:
        raise ValueError("checkpoint metric validation requires a fresh deterministic stream")
    dataset = D003ProvenanceTokenStream(
        parquet_files=parquet_files,
        tokenizer=tokenizer,
        seq_len=seq_len,
        rank=rank,
        world_size=world_size,
        batch_size=batch_size,
        seed=seed,
        runtime_shuffle=runtime_shuffle,
        global_input_token_budget=global_input_token_budget,
    )
    canonical_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer, context_len=context_len, varlen=False
    )
    loader = ParallelAwareDataLoader(
        rank=rank,
        dataset=dataset,
        batch_size=1,
        collate_fn=_single_example,
        num_workers=num_workers,
        prefetch_factor=prefetch_factor if num_workers > 0 else None,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        snapshot_every_n_steps=snapshot_every_n_steps,
    )
    return ProvenanceDataLoaderProxy(
        loader,
        ProvenanceCollator(canonical_collator),
        max_batch_size=batch_size,
    )


class D003ProvenanceTokenStream(CanonicalGlobalParquetTokenStream):
    """Canonical token stream with source-checked D003 provenance attached."""

    def __init__(
        self,
        *args: Any,
        global_input_token_budget: int | None = None,
        **kwargs: Any,
    ) -> None:
        kwargs["batch_size"] = 1
        super().__init__(*args, **kwargs)
        if global_input_token_budget is not None:
            if global_input_token_budget <= 0:
                raise ValueError("global input token budget must be positive")
            global_sequences = int(global_input_token_budget) // self.seq_len
            if global_sequences < self.world_size:
                raise ValueError(
                    "global input token budget must provide at least one sequence per rank"
                )
            self._global_sequence_budget: int | None = global_sequences
        else:
            self._global_sequence_budget = None

    @staticmethod
    def _category(metadata: Any, *, path: str, row_index: int) -> str:
        if isinstance(metadata, Mapping):
            value = metadata.get("category")
        else:
            value = None
        if value is None or not str(value).strip():
            raise ValueError(f"D003 metadata.category is missing at {path} row {row_index}")
        return str(value)

    def _iter_metadata_batches_once(self) -> Iterable[list[dict[str, Any]]]:
        """Yield metadata in the exact row order consumed by the canonical stream."""
        for file_idx, path, row_group_idx, column in self._row_group_refs_once():
            parquet = pq.ParquetFile(path)
            if not {"id", "metadata"}.issubset(parquet.schema_arrow.names):
                raise ValueError(f"D003 id or metadata column is missing from {path}")
            table = parquet.read_row_group(row_group_idx, columns=[column, "id", "metadata"])
            texts = table.column(column).to_pylist()
            document_ids = table.column("id").to_pylist()
            metadata_values = table.column("metadata").to_pylist()
            rows = [
                {
                    "row_index": row_index,
                    "text": text,
                    "document_id": document_ids[row_index],
                    "metadata": metadata_values[row_index],
                    "path": path,
                }
                for row_index, text in enumerate(texts)
                if text is not None
            ]
            if self.runtime_shuffle:
                rng_seed = self.seed + file_idx * 1_000_003 + row_group_idx
                order = np.random.default_rng(seed=rng_seed).permutation(len(rows))
                rows = [rows[int(index)] for index in order]
            iterator = iter(rows)
            while batch := list(itertools.islice(iterator, self.text_batch_size)):
                yield batch

    def _global_sequence_id_for_rank_ordinal(self, rank_ordinal: int) -> int:
        block, offset = divmod(int(rank_ordinal), self.batch_size)
        return (
            block * self.world_size * self.batch_size
            + self.rank * self.batch_size
            + offset
        )

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is not None and worker_info.id != 0:
            return iter(())
        if self.repeat or self.initial_global_sequence_index != 0:
            raise ValueError("checkpoint metric validation requires a fresh finite D003 stream")
        original_tokenizer = self.tokenizer
        tracker = _D003ProvenanceTokenizer(
            tokenizer=original_tokenizer,
            metadata_batches=self._iter_metadata_batches_once(),
            seq_len=self.seq_len,
            wanted_global_sequence=lambda sequence_id: (
                (
                    sequence_id % self.world_size == self.rank
                )
                and (
                    self._global_sequence_budget is None
                    or sequence_id < self._global_sequence_budget
                )
            ),
        )
        self.tokenizer = tracker
        canonical_iterator = super().__iter__()
        initial_rank_ordinal = self._rank_sequences_yielded

        def derived():
            rank_ordinal = initial_rank_ordinal
            try:
                while True:
                    global_sequence_id = self._global_sequence_id_for_rank_ordinal(
                        rank_ordinal
                    )
                    if (
                        self._global_sequence_budget is not None
                        and global_sequence_id >= self._global_sequence_budget
                    ):
                        break
                    try:
                        canonical_item = next(canonical_iterator)
                    except StopIteration:
                        break
                    provenance = tracker.take(global_sequence_id)
                    canonical_tokens = torch.as_tensor(
                        canonical_item["input_ids"], dtype=torch.long
                    )
                    if not torch.equal(canonical_tokens, provenance["input_ids"]):
                        raise ValueError(
                            "D003 provenance sidecar token IDs differ from the canonical stream"
                        )
                    rank_ordinal += 1
                    yield {
                        "input_ids": canonical_item["input_ids"],
                        "document_id": provenance["document_id"],
                        "category": provenance["category"],
                        "original_document_length": provenance[
                            "original_document_length"
                        ],
                        "global_sequence_id": global_sequence_id,
                    }
            finally:
                self.tokenizer = original_tokenizer

        return derived()


class _D003ProvenanceTokenizer:
    """Call the canonical tokenizer once and retain only aligned metadata sidecars."""

    def __init__(
        self,
        *,
        tokenizer: Any,
        metadata_batches: Iterable[list[dict[str, Any]]],
        seq_len: int,
        wanted_global_sequence: Any,
    ) -> None:
        self._tokenizer = tokenizer
        self._metadata_batches = iter(metadata_batches)
        self._seq_len = int(seq_len)
        self._wanted_global_sequence = wanted_global_sequence
        self._next_global_sequence_id = 0
        self._token_buffer: list[int] = []
        self._document_buffer: list[str] = []
        self._category_buffer: list[str] = []
        self._length_buffer: list[int] = []
        self._records: dict[int, dict[str, Any]] = {}

    def __getattr__(self, name: str) -> Any:
        return getattr(self._tokenizer, name)

    def __call__(self, texts: Any, *args: Any, **kwargs: Any) -> Any:
        metadata_batch = next(self._metadata_batches)
        observed_texts = list(texts)
        expected_texts = [record["text"] for record in metadata_batch]
        if observed_texts != expected_texts:
            raise ValueError(
                "D003 metadata row order differs from the canonical tokenizer batch"
            )
        encoded = self._tokenizer(texts, *args, **kwargs)
        token_rows = encoded["input_ids"]
        if len(token_rows) != len(metadata_batch):
            raise ValueError("D003 canonical tokenizer row count differs from metadata")
        for metadata_record, raw_input_ids in zip(
            metadata_batch, token_rows, strict=True
        ):
            document_id = metadata_record["document_id"]
            if document_id is None or not str(document_id).strip():
                raise ValueError(
                    "D003 id is missing at "
                    f"{metadata_record['path']} row {metadata_record['row_index']}"
                )
            category = D003ProvenanceTokenStream._category(
                metadata_record["metadata"],
                path=str(metadata_record["path"]),
                row_index=int(metadata_record["row_index"]),
            )
            input_ids = [int(token) for token in raw_input_ids]
            document_id = str(document_id)
            self._token_buffer.extend(input_ids)
            self._document_buffer.extend([document_id] * len(input_ids))
            self._category_buffer.extend([category] * len(input_ids))
            self._length_buffer.extend([len(input_ids)] * len(input_ids))
            while len(self._token_buffer) >= self._seq_len:
                global_sequence_id = self._next_global_sequence_id
                if self._wanted_global_sequence(global_sequence_id):
                    self._records[global_sequence_id] = {
                        "input_ids": torch.tensor(
                            self._token_buffer[: self._seq_len], dtype=torch.long
                        ),
                        "document_id": self._document_buffer[: self._seq_len],
                        "category": self._category_buffer[: self._seq_len],
                        "original_document_length": self._length_buffer[
                            : self._seq_len
                        ],
                    }
                del self._token_buffer[: self._seq_len]
                del self._document_buffer[: self._seq_len]
                del self._category_buffer[: self._seq_len]
                del self._length_buffer[: self._seq_len]
                self._next_global_sequence_id += 1
        return encoded

    def take(self, global_sequence_id: int) -> dict[str, Any]:
        try:
            return self._records.pop(int(global_sequence_id))
        except KeyError as error:
            raise ValueError(
                "D003 provenance sidecar is missing canonical global sequence "
                f"{global_sequence_id}"
            ) from error


def pack_tokenized_documents(
    documents: Sequence[Mapping[str, Any]], *, seq_len: int
) -> list[dict[str, Any]]:
    """Pack pre-tokenized documents without changing canonical token order.

    The canonical loader remains the token owner. This helper carries aligned
    provenance and deliberately drops the same incomplete final sequence.
    """
    if seq_len <= 0:
        raise ValueError("seq_len must be positive")
    tokens: list[int] = []
    document_ids: list[str] = []
    categories: list[str] = []
    document_lengths: list[int] = []
    for document in documents:
        input_ids = [int(token) for token in document["input_ids"]]
        document_id = str(document["document_id"])
        category = str(document["category"])
        tokens.extend(input_ids)
        document_ids.extend([document_id] * len(input_ids))
        categories.extend([category] * len(input_ids))
        document_lengths.extend([len(input_ids)] * len(input_ids))

    packed: list[dict[str, Any]] = []
    complete = len(tokens) // seq_len
    for sequence_id in range(complete):
        start = sequence_id * seq_len
        end = start + seq_len
        packed.append(
            {
                "input_ids": torch.tensor(tokens[start:end], dtype=torch.long),
                "document_id": document_ids[start:end],
                "category": categories[start:end],
                "original_document_length": document_lengths[start:end],
                "global_sequence_id": sequence_id,
            }
        )
    return packed
