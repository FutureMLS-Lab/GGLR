from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


SAMPLE_SEED = 20260814
SAMPLE_TOKENS = 8192
SOURCE_SEQUENCES = 3


@dataclass(frozen=True)
class D003Population:
    input_ids: list[list[int]]
    document_ids: list[list[str]]
    sample_global_indices: np.ndarray


def build_d003_population(tokenizer: Any, data_root: str, sequence_length: int) -> D003Population:
    import pyarrow.parquet as pq

    root = Path(data_root)
    files = [root / line for line in (root / "training_files.txt").read_text().splitlines() if line]
    tokens: list[int] = []
    document_ids: list[str] = []
    needed = SOURCE_SEQUENCES * sequence_length
    for parquet_path in files:
        table = pq.read_table(parquet_path, columns=["id", "text"])
        for row in table.to_pylist():
            encoded = tokenizer.encode(row["text"], add_special_tokens=False)
            take = min(len(encoded), needed - len(tokens))
            tokens.extend(int(token) for token in encoded[:take])
            document_ids.extend([str(row["id"])] * take)
            if len(tokens) == needed:
                break
        if len(tokens) == needed:
            break
    if len(tokens) != needed:
        raise ValueError("D003 source did not provide three complete token sequences")
    rng = np.random.default_rng(SAMPLE_SEED)
    sample_global_indices = np.sort(rng.choice(needed, size=SAMPLE_TOKENS, replace=False))
    return D003Population(
        input_ids=[tokens[index : index + sequence_length] for index in range(0, needed, sequence_length)],
        document_ids=[document_ids[index : index + sequence_length] for index in range(0, needed, sequence_length)],
        sample_global_indices=sample_global_indices,
    )
