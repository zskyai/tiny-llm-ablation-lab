"""Byte-level tokenization and memory-mapped language-model datasets."""

from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np
import torch
from torch.utils.data import Dataset


class ByteTokenizer:
    """Deterministic UTF-8 byte tokenizer with one document-boundary token."""

    eos_token_id = 256
    vocab_size = 257

    def encode(self, text: str, add_eos: bool = True) -> List[int]:
        token_ids = list(text.encode("utf-8"))
        if add_eos:
            token_ids.append(self.eos_token_id)
        return token_ids

    def decode(self, token_ids: List[int], skip_eos: bool = True) -> str:
        byte_values = []
        for token_id in token_ids:
            if token_id == self.eos_token_id and skip_eos:
                continue
            if 0 <= token_id < 256:
                byte_values.append(token_id)
        return bytes(byte_values).decode("utf-8", errors="replace")


class TokenBlockDataset(Dataset):
    """Non-overlapping next-token blocks backed by a uint16 memory map."""

    def __init__(self, path: str | Path, block_size: int) -> None:
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(
                f"token file does not exist: {self.path}. "
                "Run scripts/prepare_tinystories.py first."
            )
        if block_size <= 0:
            raise ValueError("block_size must be positive")
        self.block_size = block_size
        self.tokens = np.memmap(self.path, dtype="<u2", mode="r")
        self.n_blocks = (len(self.tokens) - 1) // block_size
        if self.n_blocks < 1:
            raise ValueError(
                f"{self.path} contains {len(self.tokens)} tokens, fewer than the "
                f"required block_size + 1 ({block_size + 1})"
            )

    def __len__(self) -> int:
        return self.n_blocks

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        if index < 0 or index >= self.n_blocks:
            raise IndexError(index)
        start = index * self.block_size
        token_slice = np.array(
            self.tokens[start : start + self.block_size + 1],
            dtype=np.int64,
            copy=True,
        )
        inputs = torch.from_numpy(token_slice[:-1])
        targets = torch.from_numpy(token_slice[1:])
        return inputs, targets

    def close(self) -> None:
        tokens = getattr(self, "tokens", None)
        mmap_handle = getattr(tokens, "_mmap", None)
        if mmap_handle is not None:
            mmap_handle.close()

    def __del__(self) -> None:
        self.close()
