# -*- coding: utf-8 -*-

from __future__ import annotations

import copy
import hashlib
import inspect
import itertools
import json
import os
import pickle
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Union

import datasets
import numpy as np
import pyarrow
import pyarrow.dataset
import pyarrow.parquet as pq
import torch
from datasets import Dataset, IterableDataset, interleave_datasets, load_dataset
try:
    from datasets.iterable_dataset import ShufflingConfig
except ImportError:
    ShufflingConfig = None
from torch.distributed.checkpoint.stateful import Stateful
try:
    from torchdata.stateful_dataloader import StatefulDataLoader
except ImportError:
    StatefulDataLoader = torch.utils.data.DataLoader
from transformers import LlamaTokenizerFast, PreTrainedTokenizer

try:
    from torchtitan.tools import utils
    from torchtitan.tools.logging import logger
except ImportError:
    import logging

    class _FallbackColor:
        red = ""
        cyan = ""
        reset = ""

    utils = type("_FallbackUtils", (), {"Color": _FallbackColor})
    logger = logging.getLogger(__name__)


I002_CANONICAL_METHOD = "canonical_global_parquet_token_stream_v2"


class BufferShuffledIterableDataset(IterableDataset):
    def __init__(
        self,
        dataset: Dataset,
        tokenizer: PreTrainedTokenizer,
        seq_len: int = 2048,
        rank: int = 0,
        world_size: int = 1,
        buffer_size: int = 1024,
    ) -> BufferShuffledIterableDataset:
        self.dataset = dataset
        self.tokenizer = tokenizer

        self.data = dataset.shard(world_size, rank)
        self.seq_len = seq_len

        self.rank = rank
        self.world_size = world_size
        self.buffer_size = buffer_size

        if tokenizer.vocab_size < torch.iinfo(torch.uint16).max:
            self.dtype = torch.uint16
        elif tokenizer.vocab_size < torch.iinfo(torch.uint32).max:
            self.dtype = torch.uint32
        else:
            self.dtype = torch.uint64
        self.states = None
        self.buffer = torch.tensor([], dtype=self.dtype)
        self.tokens = []
        self.rand_id = 0
        self.token_id = 0
        self.rng_state = None
        self._epoch = 0

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self._epoch + self.rank)
        if self.rng_state is not None:
            g.set_state(self.rng_state)

        rand_it = self.randint(0, self.buffer_size, g=g)
        if self.states is not None:
            self.data.load_state_dict(self.states)

        # max number of tokens allowed in the chunk buffer
        n_tokens = self.buffer_size * self.seq_len

        while True:
            for sample in self.tokenize(self.data):
                # keep appending the samples to the token buffer
                self.tokens += sample
                # if the token buffer is full, start sampling
                # NOTE: we first convert the token ids to a tensor of shape [n_chunks, seq_len] for efficiency
                if len(self.buffer) == 0 and len(self.tokens) >= n_tokens:
                    self.buffer = torch.tensor(self.tokens[:n_tokens], dtype=self.dtype).view(self.buffer_size, -1)
                    self.tokens = self.tokens[n_tokens:]
                if len(self.buffer) == self.buffer_size:
                    yield from self.sample(rand_it)

            n_chunks = len(self.tokens) // self.seq_len
            # handle the left tokens in the buffer
            if n_chunks > 0:
                n_tokens = n_chunks * self.seq_len
                indices = torch.randperm(n_chunks, generator=g).tolist()
                self.buffer = torch.tensor(self.tokens[:n_tokens], dtype=torch.long).view(n_chunks, -1)
                self.tokens = self.tokens[n_tokens:]
                for i in indices:
                    yield {'input_ids': self.buffer[i]}

    def tokenize(self, data, batch_size: int = 64):
        texts, states = [], []
        for sample in data:
            texts.append(sample['text'])
            states.append(self.data.state_dict())
            if len(texts) == batch_size:
                for s, tokenized in zip(states, self.tokenizer(texts, return_attention_mask=False)['input_ids']):
                    self.states = s
                    yield tokenized
                texts, states = [], []
        if len(texts) > 0:
            for s, tokenized in zip(states, self.tokenizer(texts, return_attention_mask=False)['input_ids']):
                self.states = s
                yield tokenized

    def sample(self, indices):
        n_tokens = (len(self.tokens) // self.seq_len) * self.seq_len
        while self.token_id < n_tokens:
            i = next(indices)
            start, end = self.token_id, self.token_id + self.seq_len
            self.token_id += self.seq_len
            yield {'input_ids': self.buffer[i].to(torch.long)}
            self.buffer[i] = torch.tensor(self.tokens[start:end], dtype=self.dtype)
        self.token_id = 0
        self.tokens = self.tokens[n_tokens:]

    def randint(self, low: int, high: int, buffer_size: int = 1024, g: torch.Generator = torch.Generator()) -> Iterable[int]:
        indices = torch.empty(buffer_size, dtype=torch.long)
        while True:
            # record the generator states before sampling
            self.rng_state = g.get_state()
            indices = torch.randint(low, high, (buffer_size,), out=indices, generator=g)
            for i in indices[self.rand_id:].tolist():
                self.rand_id += 1
                yield i
            self.rand_id = 0

    def set_epoch(self, epoch):
        self._epoch = epoch
        if hasattr(self.dataset, 'set_epoch'):
            self.dataset.set_epoch(epoch)

    def state_dict(self):
        return {
            'states': self.states,
            'buffer': self.buffer.clone(),
            'tokens': deepcopy(self.tokens),
            'rand_id': self.rand_id,
            'token_id': self.token_id,
            'rng_state': self.rng_state,
            'epoch': self._epoch,
        }

    def load_state_dict(self, state_dict):
        self.states = state_dict['states']
        self.buffer = state_dict['buffer'].clone()
        self.tokens = deepcopy(state_dict['tokens'])
        self.rand_id = state_dict['rand_id']
        self.token_id = state_dict['token_id']
        self.rng_state = state_dict['rng_state'].clone() if state_dict['rng_state'] is not None else None
        self._epoch = state_dict['epoch']


class OnlineTokenizedIterableDataset(IterableDataset):
    def __init__(
        self, dataset: Dataset, tokenizer: PreTrainedTokenizer, seq_len: int = 2048, rank: int = 0, world_size: int = 1
    ) -> OnlineTokenizedIterableDataset:
        self.dataset = dataset
        self.tokenizer = tokenizer

        self.data = dataset.shard(world_size, rank)
        self.seq_len = seq_len
        self.rank = rank
        self.world_size = world_size

        self.states = None
        self.tokens = []

    def __iter__(self):
        if self.states is not None:
            self.data.load_state_dict(self.states)

        while True:
            for sample in self.tokenize(self.data):
                # keep appending the samples to the token buffer
                self.tokens += sample

                while len(self.tokens) >= self.seq_len:
                    input_ids = torch.tensor(self.tokens[:self.seq_len], dtype=torch.long)
                    self.tokens = self.tokens[self.seq_len:]
                    yield {'input_ids': input_ids}

    def tokenize(self, data, buffer_size: int = 64):
        buffer, states = [], []
        for sample in data:
            if sample.get('text', None) is not None:
                buffer.append(sample['text'])
            elif sample.get('content', None) is not None:
                buffer.append(sample['content'])
            else:
                raise ValueError(f"No 'text' or 'content' field found in sample:\n{sample}")
            states.append(self.data.state_dict())
            if len(buffer) == buffer_size:
                for s, tokenized in zip(states, self.tokenizer(buffer, return_attention_mask=False)['input_ids']):
                    self.states = s
                    yield tokenized
                buffer, states = [], []
        if len(buffer) > 0:
            for s, tokenized in zip(states, self.tokenizer(buffer, return_attention_mask=False)['input_ids']):
                self.states = s
                yield tokenized

    def state_dict(self):
        return {'states': self.states, 'tokens': deepcopy(self.tokens)}

    def load_state_dict(self, state_dict):
        self.states = state_dict['states']
        self.tokens = deepcopy(state_dict['tokens'])


class CanonicalGlobalParquetTokenStream(torch.utils.data.IterableDataset):
    """Hardware-count-independent token stream for the I002 reproducibility gate."""

    def __init__(
        self,
        parquet_files: list[str],
        tokenizer: PreTrainedTokenizer,
        seq_len: int,
        rank: int,
        world_size: int,
        batch_size: int,
        seed: int = 42,
        text_batch_size: int = 64,
        repeat: bool = False,
        runtime_shuffle: bool = False,
        initial_global_sequence_index: int = 0,
        sequence_seek_index_path: str | None = None,
        sequence_seek_index: dict[str, Any] | None = None,
    ) -> None:
        if not parquet_files:
            raise ValueError("canonical global token stream requires at least one parquet file")
        if world_size <= 0:
            raise ValueError(f"world_size must be positive, got {world_size}")
        if not (0 <= rank < world_size):
            raise ValueError(f"rank {rank} must be in [0, {world_size})")
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if initial_global_sequence_index < 0:
            raise ValueError(
                f"initial_global_sequence_index must be nonnegative, got {initial_global_sequence_index}"
            )
        self.parquet_files = [str(Path(p)) for p in parquet_files]
        self.tokenizer = tokenizer
        self.seq_len = int(seq_len)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.text_batch_size = int(text_batch_size)
        self.repeat = bool(repeat)
        self.runtime_shuffle = bool(runtime_shuffle)
        self.initial_global_sequence_index = int(initial_global_sequence_index)
        self.sequence_seek_index_path = sequence_seek_index_path
        self.sequence_seek_index = sequence_seek_index
        self._rank_sequences_yielded = 0

    def state_dict(self) -> dict[str, Any]:
        return {"rank_sequences_yielded": self._rank_sequences_yielded}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self._rank_sequences_yielded = int(state_dict.get("rank_sequences_yielded", 0))

    @staticmethod
    def _text_column(parquet: pq.ParquetFile, path: str) -> str:
        names = set(parquet.schema.names)
        if "text" in names:
            return "text"
        if "content" in names:
            return "content"
        raise ValueError(f"{path} has neither 'text' nor 'content' column")

    def _row_group_refs_once(self) -> list[tuple[int, str, int, str]]:
        refs: list[tuple[int, str, int, str]] = []
        for file_idx, path in enumerate(self.parquet_files):
            parquet = pq.ParquetFile(path)
            column = self._text_column(parquet, path)
            for row_group_idx in range(parquet.num_row_groups):
                refs.append((file_idx, path, row_group_idx, column))
        if not refs:
            raise ValueError("canonical global token stream has no parquet row groups")
        if not self.runtime_shuffle:
            return refs
        order = np.random.default_rng(seed=self.seed).permutation(len(refs))
        return [refs[int(idx)] for idx in order]

    def _iter_text_batches_once(self) -> Iterable[list[str]]:
        for file_idx, path, row_group_idx, column in self._row_group_refs_once():
            parquet = pq.ParquetFile(path)
            table = parquet.read_row_group(row_group_idx, columns=[column])
            values = table.column(0).to_pylist()
            texts = [text for text in values if text is not None]
            if texts:
                if self.runtime_shuffle:
                    rng_seed = self.seed + file_idx * 1_000_003 + row_group_idx
                    order = np.random.default_rng(seed=rng_seed).permutation(len(texts))
                    texts = [texts[int(idx)] for idx in order]
                yield texts

    def _iter_texts_once(self) -> Iterable[str]:
        for texts in self._iter_text_batches_once():
            yield from texts

    def _iter_token_ids_once(
        self,
        start_ref_index: int = 0,
        start_row_index: int = 0,
        start_row_token_offset: int = 0,
    ) -> Iterable[int]:
        refs = self._row_group_refs_once()
        for ref_position, (file_idx, path, row_group_idx, column) in enumerate(
            refs[start_ref_index:], start=start_ref_index
        ):
            parquet = pq.ParquetFile(path)
            table = parquet.read_row_group(row_group_idx, columns=[column])
            values = table.column(0).to_pylist()
            rows = [(row_idx, text) for row_idx, text in enumerate(values) if text is not None]
            if ref_position == start_ref_index:
                rows = [(row_idx, text) for row_idx, text in rows if row_idx >= start_row_index]
            if not rows:
                continue
            if self.runtime_shuffle:
                rng_seed = self.seed + file_idx * 1_000_003 + row_group_idx
                order = np.random.default_rng(seed=rng_seed).permutation(len(rows))
                rows = [rows[int(idx)] for idx in order]
            iterator = iter(rows)
            first_row_after_seek = ref_position == start_ref_index
            while True:
                row_batch = list(itertools.islice(iterator, self.text_batch_size))
                if not row_batch:
                    break
                texts = [text for _, text in row_batch]
                tokenized = self.tokenizer(
                    texts,
                    return_attention_mask=False,
                    add_special_tokens=False,
                )["input_ids"]
                for row_ids in tokenized:
                    if first_row_after_seek:
                        first_row_after_seek = False
                        if start_row_token_offset:
                            if start_row_token_offset >= len(row_ids):
                                raise ValueError(
                                    "sequence seek index row_token_offset is outside the indexed row"
                                )
                            row_ids = row_ids[start_row_token_offset:]
                    yield from row_ids

    def _load_sequence_seek_index(self) -> dict[str, Any]:
        if self.sequence_seek_index is not None:
            return self.sequence_seek_index
        if not self.sequence_seek_index_path:
            raise ValueError(
                "nonzero initial_global_sequence_index requires "
                "I002_DETERMINISTIC_SEQUENCE_SEEK_INDEX_PATH"
            )
        with open(self.sequence_seek_index_path, encoding="utf-8") as f:
            return json.load(f)

    def _initial_seek_position(self) -> tuple[int, int, int]:
        if self.initial_global_sequence_index == 0:
            return 0, 0, 0
        if self.runtime_shuffle:
            raise ValueError("nonzero deterministic sequence seek requires runtime_shuffle=False")
        index = self._load_sequence_seek_index()
        entries = index.get("entries", index)
        entry = entries.get(str(self.initial_global_sequence_index))
        if entry is None:
            raise ValueError(
                "sequence seek index has no entry for global sequence "
                f"{self.initial_global_sequence_index}"
            )
        entry_path = str(Path(entry["path"]))
        entry_row_group = int(entry["row_group_idx"])
        refs = self._row_group_refs_once()
        for ref_index, (_, path, row_group_idx, _) in enumerate(refs):
            if str(Path(path)) == entry_path and int(row_group_idx) == entry_row_group:
                return (
                    ref_index,
                    int(entry.get("row_index", 0)),
                    int(entry.get("row_token_offset", 0)),
                )
        raise ValueError(
            "sequence seek index entry does not match the canonical parquet manifest: "
            f"{entry_path} row_group={entry_row_group}"
        )

    def _iter_sequences(self) -> Iterable[tuple[int, torch.Tensor]]:
        global_sequence_idx = self.initial_global_sequence_index
        while True:
            start_ref_index, start_row_index, start_row_token_offset = self._initial_seek_position()
            token_iter = self._iter_token_ids_once(
                start_ref_index=start_ref_index,
                start_row_index=start_row_index,
                start_row_token_offset=start_row_token_offset,
            )
            buffer: list[int] = []
            for token_id in token_iter:
                buffer.append(int(token_id))
                if len(buffer) == self.seq_len:
                    yield global_sequence_idx, torch.tensor(buffer, dtype=torch.long)
                    global_sequence_idx += 1
                    buffer = []
            if not self.repeat:
                break
            self.initial_global_sequence_index = 0

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is not None and worker_info.id != 0:
            return iter(())
        rank_yield_idx = 0
        rank_start = self.rank * self.batch_size
        rank_end = rank_start + self.batch_size
        global_microbatch = self.world_size * self.batch_size
        def _iterator():
            nonlocal rank_yield_idx
            for global_sequence_idx, input_ids in self._iter_sequences():
                slot = global_sequence_idx % global_microbatch
                if rank_start <= slot < rank_end:
                    if rank_yield_idx < self._rank_sequences_yielded:
                        rank_yield_idx += 1
                        continue
                    self._rank_sequences_yielded += 1
                    rank_yield_idx += 1
                    yield {"input_ids": input_ids}
        return _iterator()


def _split_canonical_data_files(data_files: Any) -> list[str]:
    if data_files:
        if isinstance(data_files, (list, tuple)):
            return [str(p) for p in data_files]
        else:
            return [str(p).strip() for p in str(data_files).split(",") if str(p).strip()]
    return []


def _normalize_canonical_parquet_path(dataset_root: str, path: str) -> str:
    parquet_path = Path(path).expanduser()
    if not parquet_path.is_absolute():
        parquet_path = Path(dataset_root).expanduser() / parquet_path
    return str(parquet_path.resolve(strict=False))


def _expand_canonical_manifest_file(dataset_root: str, path: str) -> list[str] | None:
    manifest_path = Path(_normalize_canonical_parquet_path(dataset_root, path))
    if manifest_path.suffix != ".txt" or not manifest_path.is_file():
        return None
    paths = [line.strip() for line in manifest_path.read_text().splitlines() if line.strip()]
    return [_normalize_canonical_parquet_path(str(manifest_path.parent), p) for p in paths]


def resolve_canonical_parquet_files(dataset_root: str, data_files: Any = None) -> list[str]:
    if data_files:
        paths = _split_canonical_data_files(data_files)
    else:
        paths = sorted(str(p) for p in Path(dataset_root).rglob("*.parquet"))
    resolved: list[str] = []
    for path in paths:
        manifest_paths = _expand_canonical_manifest_file(dataset_root, path)
        if manifest_paths is not None:
            resolved.extend(manifest_paths)
        else:
            resolved.append(_normalize_canonical_parquet_path(dataset_root, path))
    seen: set[str] = set()
    duplicates: list[str] = []
    for path in resolved:
        if path in seen:
            duplicates.append(path)
        else:
            seen.add(path)
    if duplicates:
        raise ValueError("duplicate canonical parquet files: " + ", ".join(duplicates))
    missing = [p for p in resolved if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError("canonical parquet files not found: " + ", ".join(missing))
    return resolved


def validate_canonical_train_validation_files(
    dataset_root: str,
    train_data_files: Any,
    validation_data_files: Any,
) -> tuple[list[str], list[str]]:
    train_files = resolve_canonical_parquet_files(dataset_root, train_data_files)
    validation_files = resolve_canonical_parquet_files(dataset_root, validation_data_files)
    overlap = sorted(set(train_files) & set(validation_files))
    if overlap:
        raise ValueError("train/validation parquet overlap: " + ", ".join(overlap))
    return train_files, validation_files


def _resolve_parquet_manifest_data_files(dataset_root: str, data_files: Any = None) -> Any:
    if not data_files:
        return data_files
    paths = _split_canonical_data_files(data_files)
    resolved: list[str] = []
    expanded_any = False
    for path in paths:
        manifest_paths = _expand_canonical_manifest_file(dataset_root, path)
        if manifest_paths is None:
            resolved.append(path)
            continue
        if manifest_paths and all(
            Path(manifest_path).suffix == ".parquet" and Path(manifest_path).is_file()
            for manifest_path in manifest_paths
        ):
            resolved.extend(manifest_paths)
            expanded_any = True
        else:
            resolved.append(path)
    return resolved if expanded_any else data_files


def canonical_global_token_batch_digest(
    parquet_files: list[str],
    tokenizer: PreTrainedTokenizer,
    *,
    seq_len: int,
    world_size: int,
    batch_size: int,
    grad_accum: int,
    steps: int = 1,
    seed: int = 42,
    runtime_shuffle: bool = False,
) -> str:
    required = world_size * batch_size * grad_accum * steps
    rank_iterators = [
        iter(
            CanonicalGlobalParquetTokenStream(
                parquet_files=parquet_files,
                tokenizer=tokenizer,
                seq_len=seq_len,
                rank=rank,
                world_size=world_size,
                batch_size=batch_size,
                seed=seed,
                repeat=False,
                runtime_shuffle=runtime_shuffle,
            )
        )
        for rank in range(world_size)
    ]
    digest = hashlib.sha256()
    for sequence_idx in range(required):
        slot = sequence_idx % (world_size * batch_size)
        rank = slot // batch_size
        try:
            input_ids = next(rank_iterators[rank])["input_ids"]
        except StopIteration as exc:
            raise RuntimeError(
                f"canonical stream ended after {sequence_idx} sequences, required {required}"
            ) from exc
        step = sequence_idx // (world_size * batch_size * grad_accum)
        within_step = sequence_idx % (world_size * batch_size * grad_accum)
        accum = within_step // (world_size * batch_size)
        digest.update(np.asarray([step, accum, sequence_idx], dtype="<u8").tobytes())
        digest.update(input_ids.numpy().astype("<i4", copy=False).tobytes())
    return digest.hexdigest()


def build_canonical_global_tokenizer(tokenizer_path: str) -> PreTrainedTokenizer:
    return LlamaTokenizerFast.from_pretrained(tokenizer_path)


def build_canonical_global_dataloader(
    dataset_root: str,
    tokenizer: PreTrainedTokenizer,
    rank: int,
    world_size: int,
    batch_size: int,
    seq_len: int,
    context_len: Optional[int] = None,
    data_files: Any = None,
    tokenizer_path: str | None = None,
    seed: int = 42,
    num_workers: int = 2,
    prefetch_factor: int = 2,
    pin_memory: bool = False,
    persistent_workers: bool = False,
    snapshot_every_n_steps: Optional[int] = 1,
    runtime_shuffle: bool = False,
    resume_from_environment: bool = True,
):
    parquet_files = resolve_canonical_parquet_files(dataset_root, data_files)
    if tokenizer_path:
        tokenizer = build_canonical_global_tokenizer(tokenizer_path)
    initial_global_sequence_index = (
        int(os.environ.get("I002_DETERMINISTIC_RESUME_GLOBAL_SEQUENCE_INDEX", "0"))
        if resume_from_environment
        else 0
    )
    sequence_seek_index_path = (
        os.environ.get("I002_DETERMINISTIC_SEQUENCE_SEEK_INDEX_PATH")
        if resume_from_environment
        else None
    )
    logger.info(
        "Using %s(runtime_shuffle=%s, initial_global_sequence_index=%d, sequence_seek_index_path=%s) with %d parquet files, rank=%d, world_size=%d, batch_size=%d, seq_len=%d",
        I002_CANONICAL_METHOD,
        runtime_shuffle,
        initial_global_sequence_index,
        sequence_seek_index_path,
        len(parquet_files),
        rank,
        world_size,
        batch_size,
        seq_len,
    )
    dataset = CanonicalGlobalParquetTokenStream(
        parquet_files=parquet_files,
        tokenizer=tokenizer,
        seq_len=seq_len,
        rank=rank,
        world_size=world_size,
        batch_size=batch_size,
        seed=seed,
        runtime_shuffle=runtime_shuffle,
        initial_global_sequence_index=initial_global_sequence_index,
        sequence_seek_index_path=sequence_seek_index_path,
    )
    return ParallelAwareDataLoader(
        rank=rank,
        dataset=dataset,
        batch_size=batch_size,
        collate_fn=DataCollatorForLanguageModeling(tokenizer=tokenizer, context_len=context_len, varlen=False),
        num_workers=num_workers,
        prefetch_factor=prefetch_factor if num_workers > 0 else None,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        snapshot_every_n_steps=snapshot_every_n_steps,
    )


class BufferShuffledExamplesIterable(datasets.iterable_dataset.BufferShuffledExamplesIterable):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def _init_state_dict(self) -> dict:
        self._state_dict = self.ex_iterable._init_state_dict()
        self._state_dict['mem_buffer'] = ([],)
        self._state_dict['bit_generator_state'] = self.generator.bit_generator.state
        self._state_dict['bit_generator_index_offset'] = 0
        self._state_dict['bit_generator_index_offset_shuffle'] = 0
        return self._state_dict

    def __iter__(self):
        buffer_size = self.buffer_size
        rng = deepcopy(self.generator)
        # this is the shuffle buffer that we keep in memory
        mem_buffer = self._state_dict['mem_buffer'][0] if self._state_dict else []
        # this is an infinite iterator that randomly samples the index of the source to pick examples from
        index_offset = self._state_dict['bit_generator_index_offset'] if self._state_dict else 0
        if self._state_dict:
            rng.bit_generator.state = self._state_dict['bit_generator_state']
        indices_iterator = self._iter_random_indices(rng, buffer_size, random_batch_size=buffer_size)
        # skip already consumed ones
        for _ in range(index_offset):
            i = next(indices_iterator)

        for x in self.ex_iterable:
            if len(mem_buffer) < buffer_size:  # if the buffer is not full, keep filling the buffer
                mem_buffer.append(x)
            else:  # otherwise, pick an example from it
                i = next(indices_iterator)
                index_offset = (index_offset + 1) % buffer_size
                if self._state_dict:
                    self._state_dict['bit_generator_index_offset'] = index_offset
                    if index_offset == 0:
                        self._state_dict['bit_generator_state'] = rng.bit_generator.state
                selected = mem_buffer[i]
                mem_buffer[i] = x  # replace the picked example by a new one
                yield selected

        index_offset = self._state_dict['bit_generator_index_offset_shuffle'] if self._state_dict else 0
        if self._state_dict:
            rng.bit_generator.state = self._state_dict['bit_generator_state']

        # when we run out of examples, we shuffle the remaining examples in the buffer and yield them
        for i in rng.permutation(len(mem_buffer))[index_offset:].tolist():
            index_offset = index_offset + 1
            if self._state_dict:
                self._state_dict['bit_generator_index_offset_shuffle'] = index_offset
            yield mem_buffer[i]

    def _iter_arrow(self):
        buffer_size = self.buffer_size
        rng = deepcopy(self.generator)
        mem_buffer = self._state_dict['mem_buffer'][0] if self._state_dict else []
        index_offset = self._state_dict['bit_generator_index_offset'] if self._state_dict else 0
        if self._state_dict:
            rng.bit_generator.state = self._state_dict['bit_generator_state']
        indices_iterator = self._iter_random_indices(rng, buffer_size, random_batch_size=buffer_size)
        for _ in range(index_offset):
            next(indices_iterator)

        for item in self.ex_iterable.iter_arrow():
            if len(mem_buffer) < buffer_size:
                mem_buffer.append(item)
            else:
                i = next(indices_iterator)
                index_offset = (index_offset + 1) % buffer_size
                if self._state_dict:
                    self._state_dict['bit_generator_index_offset'] = index_offset
                    if index_offset == 0:
                        self._state_dict['bit_generator_state'] = rng.bit_generator.state
                selected = mem_buffer[i]
                mem_buffer[i] = item
                yield selected

        index_offset = self._state_dict['bit_generator_index_offset_shuffle'] if self._state_dict else 0
        if self._state_dict:
            rng.bit_generator.state = self._state_dict['bit_generator_state']
        for i in rng.permutation(len(mem_buffer))[index_offset:].tolist():
            index_offset += 1
            if self._state_dict:
                self._state_dict['bit_generator_index_offset_shuffle'] = index_offset
            yield mem_buffer[i]

    def shuffle_data_sources(self, generator: np.random.Generator) -> BufferShuffledExamplesIterable:
        """Shuffle the wrapped examples iterable as well as the shuffling buffer."""
        return BufferShuffledExamplesIterable(
            self.ex_iterable.shuffle_data_sources(generator), buffer_size=self.buffer_size, generator=generator
        )

    def shard_data_sources(self, num_shards: int, index: int, contiguous=True) -> BufferShuffledExamplesIterable:
        """Keep only the requested shard."""
        return BufferShuffledExamplesIterable(
            self.ex_iterable.shard_data_sources(num_shards, index, contiguous=contiguous),
            buffer_size=self.buffer_size,
            generator=self.generator,
        )

    def load_state_dict(self, state_dict: dict) -> dict:
        def _inner_load_state_dict(state, new_state):
            if new_state is not None and isinstance(state, dict):
                for key in new_state:
                    state[key] = _inner_load_state_dict(state[key], new_state[key])
                return state
            elif new_state is not None and isinstance(state, list):
                for i in range(len(state)):
                    state[i] = _inner_load_state_dict(state[i], new_state[i])
                return state
            return new_state

        return _inner_load_state_dict(self._state_dict, state_dict)


def shuffle(
    dataset: IterableDataset,
    seed: int = 42,
    generator: np.random.Generator = None,
    buffer_size: int = 1024,
):
    generator = np.random.default_rng(seed) if generator is None else deepcopy(generator)
    kwargs = dict(
        ex_iterable=BufferShuffledExamplesIterable(dataset._ex_iterable, buffer_size=buffer_size, generator=generator),
        info=dataset._info.copy(),
        split=dataset._split,
        formatting=dataset._formatting,
        distributed=copy.deepcopy(dataset._distributed),
        token_per_repo_id=dataset._token_per_repo_id,
    )
    if ShufflingConfig is not None:
        kwargs["shuffling"] = ShufflingConfig(generator=generator, _original_seed=seed)
    return IterableDataset(**kwargs)


@dataclass
class DataCollatorForLanguageModeling:
    """
    Data collator used for language modeling. Inputs are dynamically padded if `varlen=False`.
    If `varlen=True`, sequences are expected to be concatenated, and labels match inputs.

    Args:
        tokenizer ([`PreTrainedTokenizer`] or [`PreTrainedTokenizerFast`]):
            The tokenizer used for encoding the data.
        context_len (`int`, optional):
            When `varlen=True`, sequences longer than this length within a document
            (as determined by `cu_seqlens`) will be further chunked.
        varlen (`bool`):
            Whether to handle variable length concatenated sequences (`True`) or padded batches (`False`).

    Returns:
        A dictionary with the following keys:
        - `input_ids`: Tensor of input IDs. Shape `[batch_size, seq_len]` if `varlen=False`, `[1, total_len]` if `varlen=True`.
        - `labels`: Tensor of labels. Shape matches `input_ids`. Padding positions are masked with -100 if `varlen=False`.
        - `attention_mask`: Tensor indicating non-padding tokens (only if `varlen=False`). Shape matches `input_ids`.
        - `cu_seqlens`: Tensor of cumulative sequence lengths (only if `varlen=True`). Shape `[1, num_sequences + 1]`.

    NOTE: When `varlen=True`, the `batch_size` must be 1.
    """

    tokenizer: PreTrainedTokenizer
    context_len: Optional[int] = None
    varlen: bool = False

    def __call__(self, examples: List[Union[List[int], Dict[str, Any]]]) -> Dict[str, Any]:
        if not isinstance(examples[0], Dict):
            examples = [{'input_ids': example} for example in examples]

        def tensorize(example: Dict[str, Any]) -> Dict[str, Any]:
            tensorized = {}
            for key in ['input_ids', 'cu_seqlens']:
                if key not in example:
                    continue
                if isinstance(example[key], List):
                    tensorized[key] = torch.tensor(example[key], dtype=torch.long)
                elif isinstance(example[key], np.ndarray):
                    tensorized[key] = torch.from_numpy(example[key])
                else:
                    tensorized[key] = example[key]
            return tensorized

        examples = list(map(tensorize, examples))

        if not self.varlen:
            # --- Handling for varlen=False (Batch Padding) ---
            length_of_first = examples[0]['input_ids'].size(0)
            needs_padding = not all(example['input_ids'].size(0) == length_of_first for example in examples)

            if needs_padding:
                # Check for pad token if padding is actually required
                if self.tokenizer.pad_token_id is None:
                    raise ValueError(
                        f'You are attempting to pad samples but the tokenizer you are using '
                        f'({self.tokenizer.__class__.__name__}) does not have a pad token.'
                    )
                # Pad using the tokenizer, ensuring attention_mask is returned
                batch = self.tokenizer.pad(examples, return_tensors='pt', return_attention_mask=True)
            else:
                # No padding needed, stack directly and create a full attention mask
                input_ids = torch.stack([example['input_ids'] for example in examples], dim=0)
                batch = {
                    'input_ids': input_ids,
                    # Create attention mask of all ones
                    'attention_mask': torch.ones_like(input_ids),
                }

            # Create labels by cloning input_ids
            labels = batch['input_ids'].clone()
            # Mask labels only where attention_mask is 0 (padding positions)
            if 'attention_mask' in batch:
                labels[batch['attention_mask'] == 0] = -100
            batch['labels'] = labels

        else:
            # --- Handling for varlen=True (Concatenated Sequences) ---
            if len(examples) > 1:
                raise ValueError('The batch size must be 1 for inputs with variable lengths (varlen=True).')

            batch = {'input_ids': torch.cat([example['input_ids'] for example in examples], dim=0).unsqueeze(0)}

            # --- cu_seqlens calculation logic remains the same ---
            if 'cu_seqlens' in examples[0]:
                batch['cu_seqlens'] = (
                    torch.cat([example['cu_seqlens'] for example in examples], dim=0).unsqueeze(0).to(dtype=torch.int32)
                )  # Ensure int32
            else:
                # determine boundaries by bos/eos positions
                # Check for bos_token_id first
                if self.tokenizer.bos_token_id is not None:
                    cu_seqlens = []
                    # Handle case where the sequence doesn't start with BOS
                    if batch['input_ids'][0, 0] != self.tokenizer.bos_token_id:
                        cu_seqlens.append(torch.tensor([0], device=batch['input_ids'].device))  # Match device
                    # Find all BOS token positions
                    bos_positions = torch.where(batch['input_ids'].eq(self.tokenizer.bos_token_id))[1]
                    # Ensure bos_positions is on the correct device if empty
                    if bos_positions.numel() == 0 and len(cu_seqlens) > 0:
                        cu_seqlens.append(bos_positions.to(cu_seqlens[0].device))
                    elif bos_positions.numel() > 0:
                        cu_seqlens.append(bos_positions)
                    # Add the end of the entire batch
                    cu_seqlens.append(
                        torch.tensor([batch['input_ids'].size(1)], device=batch['input_ids'].device)
                    )  # Match device and use size(1)
                    # Filter out empty tensors before cat
                    cu_seqlens = [t for t in cu_seqlens if t.numel() > 0]
                    if not cu_seqlens:  # Handle case where input is empty or has no BOS
                        batch['cu_seqlens'] = torch.tensor(
                            [0, batch['input_ids'].size(1)], dtype=torch.int32, device=batch['input_ids'].device
                        )
                    else:
                        batch['cu_seqlens'] = torch.cat(cu_seqlens, dim=0).to(dtype=torch.int32)

                # Else, check for eos_token_id
                elif self.tokenizer.eos_token_id is not None:
                    cu_seqlens = [torch.tensor([0], device=batch['input_ids'].device)]  # Match device
                    # Find positions *after* EOS tokens
                    eos_positions = torch.where(batch['input_ids'].eq(self.tokenizer.eos_token_id))[1] + 1
                    # Ensure eos_positions is on the correct device if empty
                    if eos_positions.numel() > 0:
                        cu_seqlens.append(eos_positions)
                    # Handle case where the sequence doesn't end with EOS
                    if batch['input_ids'][0, -1] != self.tokenizer.eos_token_id:
                        # Only add the final length if the last found EOS wasn't already the end
                        if eos_positions.numel() == 0 or eos_positions[-1] != batch['input_ids'].size(1):
                            cu_seqlens.append(
                                torch.tensor([batch['input_ids'].size(1)], device=batch['input_ids'].device)
                            )  # Match device and use size(1)
                    # Filter out empty tensors before cat
                    cu_seqlens = [t for t in cu_seqlens if t.numel() > 0]
                    if not cu_seqlens:  # Handle case where input is empty or has no EOS
                        batch['cu_seqlens'] = torch.tensor(
                            [0, batch['input_ids'].size(1)], dtype=torch.int32, device=batch['input_ids'].device
                        )
                    else:
                        batch['cu_seqlens'] = torch.cat(cu_seqlens, dim=0).to(dtype=torch.int32)
                # Else, neither BOS nor EOS is usable
                else:
                    raise ValueError(
                        'For varlen=True without precomputed cu_seqlens, the tokenizer must have either a bos_token_id '
                        'or an eos_token_id defined to act as sequence separators.'
                    )

                # --- cu_seqlens validation checks remain the same ---
                if batch['cu_seqlens'].numel() < 2:
                    raise ValueError(f'Calculated cu_seqlens must have at least start and end: {batch["cu_seqlens"]}')
                if not torch.all(batch['cu_seqlens'][1:] >= batch['cu_seqlens'][:-1]):
                    raise ValueError(f'Calculated cu_seqlens are not monotonically increasing: {batch["cu_seqlens"]}')
                if batch['cu_seqlens'][0] != 0:
                    raise ValueError(f'Calculated cu_seqlens do not start at 0: {batch["cu_seqlens"]}')
                if batch['cu_seqlens'][-1] != batch['input_ids'].size(1):
                    # Allow empty sequence case where cu_seqlens=[0, 0] and input_ids.size(1)=0
                    if not (batch['cu_seqlens'].tolist() == [0, 0] and batch['input_ids'].size(1) == 0):
                        raise ValueError(
                            f'Calculated cu_seqlens do not end at total length {batch["input_ids"].size(1)}: '
                            f'{batch["cu_seqlens"]}'
                        )

                # --- context_len splitting logic remains the same ---
                if self.context_len is not None:
                    # This logic splits sequences based on context_len *after* initial boundaries are found
                    bos = batch['cu_seqlens'][:-1].tolist()
                    eos = batch['cu_seqlens'][1:].tolist()
                    # Handle empty sequences between boundaries
                    split_boundaries = []
                    for i, j in zip(bos, eos):
                        if i < j:  # Only process non-empty sequences
                            split_boundaries.append(torch.arange(i, j, self.context_len, device=batch['input_ids'].device))
                    # Add the final end point if it wasn't included by arange
                    final_end_point = torch.tensor([batch['input_ids'].size(1)], device=batch['input_ids'].device)
                    # Concatenate all boundaries
                    if not split_boundaries:  # Handle case of completely empty input
                        batch['cu_seqlens'] = torch.tensor([0, 0], dtype=torch.int32, device=batch['input_ids'].device)
                    else:
                        batch['cu_seqlens'] = torch.cat(split_boundaries + [final_end_point]).to(dtype=torch.int32)
                        # Ensure uniqueness and sort, as arange might duplicate the endpoint
                        batch['cu_seqlens'] = torch.unique(batch['cu_seqlens'])

            # Create labels directly from input_ids, NO padding mask needed for varlen
            labels = batch['input_ids'].clone()
            batch['labels'] = labels

        return batch


class ParallelAwareDataLoader(StatefulDataLoader, Stateful):
    """
    A wrapper around the StatefulDataLoader that ensures that the state is stored only once per DP rank.
    """

    def __init__(
        self,
        rank: int,
        dataset: IterableDataset,
        batch_size: int,
        collate_fn: Callable,
        num_workers: int = 0,
        pin_memory: bool = False,
        prefetch_factor: int = 2,
        persistent_workers: bool = False,
        snapshot_every_n_steps: Optional[int] = 1,
    ):
        # PyTorch forbids a non-None prefetch_factor when num_workers == 0
        # (single-process loading does no prefetching). Callers that disable
        # workers -- e.g. the router-health anchor-batch builder -- would
        # otherwise hit ValueError, so normalise it here.
        if num_workers == 0:
            prefetch_factor = None
        kwargs = dict(
            dataset=dataset,
            batch_size=batch_size,
            collate_fn=collate_fn,
            num_workers=num_workers,
            pin_memory=pin_memory,
            prefetch_factor=prefetch_factor,
            persistent_workers=persistent_workers,
        )
        if "snapshot_every_n_steps" in inspect.signature(StatefulDataLoader.__init__).parameters:
            kwargs["snapshot_every_n_steps"] = snapshot_every_n_steps
        super().__init__(**kwargs)
        self.rank = rank
        self._resume_torch_rng_state: Optional[torch.Tensor] = None

    def __iter__(self):
        iterator = super().__iter__()
        if self._resume_torch_rng_state is not None:
            torch.set_rng_state(self._resume_torch_rng_state)
            self._resume_torch_rng_state = None
        return iterator

    def state_dict(self) -> Dict[str, Any]:
        # Store state only for dp rank to avoid replicating the same state across other dimensions
        loader_state = super().state_dict()
        torch_rng_state = (
            self._resume_torch_rng_state
            if self._resume_torch_rng_state is not None
            else torch.get_rng_state()
        )
        state = {
            "loader": loader_state,
            "torch_rng_state": torch_rng_state.clone(),
        }
        dataset_state_fn = getattr(self.dataset, "state_dict", None)
        if callable(dataset_state_fn):
            state["dataset"] = dataset_state_fn()
        return {f'rank_{self.rank}': pickle.dumps(state)}

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        # State being empty is valid
        if not state_dict:
            return

        if f'rank_{self.rank}' not in state_dict:
            logger.warning(f'DataLoader state is empty for dp rank {self.rank}, expected key rank_{self.rank}')
            return
        target_state_was_materialized = self._iterator is not None
        legacy_resume_torch_rng_state = (
            torch.get_rng_state().clone() if target_state_was_materialized else None
        )
        state = pickle.loads(state_dict[f'rank_{self.rank}'])
        if isinstance(state, dict) and "loader" in state:
            super().load_state_dict(state["loader"])
            dataset_load_fn = getattr(self.dataset, "load_state_dict", None)
            if callable(dataset_load_fn) and "dataset" in state:
                dataset_load_fn(state["dataset"])
            saved_torch_rng_state = state.get("torch_rng_state")
            self._resume_torch_rng_state = (
                saved_torch_rng_state.clone()
                if saved_torch_rng_state is not None
                else legacy_resume_torch_rng_state
            )
        else:
            super().load_state_dict(state)
            self._resume_torch_rng_state = legacy_resume_torch_rng_state


def build_dataset(
    dataset: str,
    dataset_name: str = None,
    dataset_split: str = 'train',
    data_dir: str = None,
    data_files: str = None,
    data_probs: List[float] = None,
    streaming: bool = False,
    shuffle_buffer_size: int = 1024,
    parquet_prefetch_limit: int = 1,
    parquet_range_size_mb: int = 32,
    dp_degree: Optional[int] = None,
    num_workers: int = 32,
    seed: Optional[int] = None,
    streaming_shuffle: bool = True,
) -> IterableDataset:
    color = utils.Color
    min_num_shards = dp_degree * num_workers if dp_degree else None
    dataset_path = dataset  # Save original path before reassignment
    streaming_shuffle_env = os.environ.get("FLAME_STREAMING_SHUFFLE")
    if streaming_shuffle_env is not None:
        streaming_shuffle = streaming_shuffle_env.strip().lower() not in {"0", "false", "no", "off"}

    # Configure Parquet prefetching and buffering for streaming mode
    fragment_scan_options = pyarrow.dataset.ParquetFragmentScanOptions(
        cache_options=pyarrow.CacheOptions(
            prefetch_limit=parquet_prefetch_limit,
            range_size_limit=parquet_range_size_mb << 20,  # Convert MiB to bytes
        ),
    )
    logger.info(
        f"Parquet streaming config: prefetch_limit={parquet_prefetch_limit}, "
        f"range_size={parquet_range_size_mb}MiB"
    )

    if len(dataset.split(',')) == 1:
        hf_data_files = _resolve_parquet_manifest_data_files(dataset_path, data_files)
        dataset = load_dataset(
            path=dataset,
            name=dataset_name,
            split=dataset_split,
            data_dir=data_dir,
            data_files=hf_data_files,
            trust_remote_code=True,
            streaming=streaming,
            num_proc=num_workers if not streaming else None,
            fragment_scan_options=fragment_scan_options,
        )
        logger.info(f"Shuffling the dataset with seed {seed}")
        if not streaming:
            # the states of map-style dataset is recoverable after shuffling
            if seed is not None:
                dataset = dataset.shuffle(seed=seed)
            if min_num_shards is not None:
                dataset = dataset.to_iterable_dataset(num_shards=min_num_shards)
        else:
            if min_num_shards is not None and dataset.num_shards < min_num_shards:
                logger.warning(
                    f"{color.red}"
                    f"Dataset {dataset} has insufficient shards ({dataset.num_shards}). "
                    f"Need {min_num_shards} shards minimum for {dp_degree} data parallel workers × "
                    f"{num_workers} dataloader workers. "
                    f"Disabling the streaming mode and resharding dataset to {min_num_shards} shards."
                    f"{color.reset}"
                )
                dataset = load_dataset(
                    path=dataset_path,
                    name=dataset_name,
                    split=dataset_split,
                    data_dir=data_dir,
                    data_files=hf_data_files,
                    trust_remote_code=True,
                    streaming=False,
                    num_proc=num_workers,
                )
                if seed is not None:
                    dataset = dataset.shuffle(seed=seed)
                dataset = dataset.to_iterable_dataset(num_shards=min_num_shards)
            else:
                if seed is not None and streaming_shuffle:
                    dataset = shuffle(dataset, seed=seed, buffer_size=shuffle_buffer_size)
    else:
        datasets = dataset.split(",")
        if dataset_name is not None:
            dataset_names = [
                name or None for name in dataset_name.split(",")
            ]
            assert len(dataset_names) == len(datasets), (
                "The number of dataset names must match the number of datasets"
            )
        else:
            dataset_names = [None] * len(datasets)
        if dataset_split is not None:
            dataset_splits = [split or "train"for split in dataset_split.split(",")]
            assert len(dataset_splits) == len(datasets), (
                "The number of dataset splits must match the number of datasets"
            )
        else:
            dataset_splits = ["train"] * len(datasets)
        if data_dir is not None:
            data_dirs = [
                data_dir or None for data_dir in data_dir.split(",")
            ]
            assert len(data_dirs) == len(datasets), (
                "The number of data dirs must match the number of datasets"
            )
        else:
            data_dirs = [None] * len(datasets)
        if data_files is not None:
            data_files = data_files.split(",")
            assert len(data_files) == len(datasets), (
                "The number of data files must match the number of datasets"
            )
        else:
            data_files = [None] * len(datasets)
        if data_probs is not None:
            data_probs = [float(p) for p in data_probs.split(",")]
            assert len(data_probs) == len(datasets), (
                "The number of data probabilities must match the number of datasets"
            )
        else:
            raise ValueError(
                "Data sampling probabilities are required if using multiple datasets"
            )

        subsets = []
        for i, prob in enumerate(data_probs):
            subset = load_dataset(
                path=datasets[i],
                name=dataset_names[i],
                split=dataset_splits[i],
                data_dir=data_dirs[i],
                data_files=data_files[i],
                trust_remote_code=True,
                streaming=streaming,
                num_proc=(
                    num_workers
                    if not streaming
                    else None
                ),
                fragment_scan_options=fragment_scan_options,
            )
            logger.info(
                f"Subset {color.cyan}{datasets[i]}"
                + (f":{dataset_names[i]} " if dataset_names[i] else " ")
                + f"(p = {prob:.3f}){color.reset}:\n"
                + f"{subset}"
            )

            logger.info(f"Shuffling the dataset with seed {seed}")
            if not streaming:
                # the states of map-style dataset is recoverable after shuffling
                if seed is not None:
                    subset = subset.shuffle(seed=seed)
                if min_num_shards is not None:
                    subset = subset.to_iterable_dataset(num_shards=min_num_shards)
            else:
                if min_num_shards is not None and subset.num_shards < min_num_shards:
                    logger.warning(
                        f"{color.red}"
                        f"Dataset {datasets[i]} has insufficient shards ({subset.num_shards}). "
                        f"Need {min_num_shards} shards minimum for desired data parallel workers × "
                        f"{num_workers} dataloader workers. "
                        f"Resharding dataset to {min_num_shards} shards and disabling streaming mode."
                        f"{color.reset}"
                    )
                    # again, it's ok to directly shuffle the map-style dataset
                    # we expect an error raised if the map-style dataset still has not enough data shards
                    subset = load_dataset(
                        path=datasets[i],
                        name=dataset_names[i],
                        split=dataset_splits[i],
                        data_dir=data_dirs[i],
                        data_files=data_files[i],
                        trust_remote_code=True,
                        streaming=False,
                        num_proc=num_workers,
                    )
                    if seed is not None:
                        subset = subset.shuffle(seed=seed)
                    subset = subset.to_iterable_dataset(num_shards=min_num_shards)
                else:
                    # we set relatively small buffer size here as interleaving could provide some randomness
                    if seed is not None and streaming_shuffle:
                        subset = shuffle(subset, seed=seed, buffer_size=max(128, shuffle_buffer_size // len(datasets)))

            if "text" in subset.column_names:
                subset = subset.select_columns("text")
            elif "content" in subset.column_names:
                subset = subset.select_columns("content")
            else:
                raise ValueError(
                    f"Subset {datasets[i]} has no 'text' or 'content' column"
                )
            subsets.append(subset)

        logger.info(
            f"Interleaving {len(subsets)} datasets with probabilities {data_probs}"
        )
        dataset = interleave_datasets(
            datasets=subsets,
            probabilities=data_probs,
            stopping_strategy="all_exhausted",
            seed=seed,
        )
    logger.info(f"{dataset}")
    return dataset


def build_dataloader(
    dataset: IterableDataset,
    tokenizer: PreTrainedTokenizer,
    rank: int,
    world_size: int,
    batch_size: int,
    seq_len: int,
    context_len: Optional[int] = None,
    varlen: bool = False,
    num_workers: int = 0,
    pin_memory: bool = False,
    persistent_workers: bool = False,
    snapshot_every_n_steps: Optional[int] = 1,
):
    dataset = OnlineTokenizedIterableDataset(
        dataset=dataset, tokenizer=tokenizer, seq_len=seq_len, rank=rank, world_size=world_size
    )
    return ParallelAwareDataLoader(
        rank=rank,
        dataset=dataset,
        batch_size=batch_size,
        collate_fn=DataCollatorForLanguageModeling(tokenizer=tokenizer, context_len=context_len, varlen=varlen),
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        snapshot_every_n_steps=snapshot_every_n_steps,
    )
