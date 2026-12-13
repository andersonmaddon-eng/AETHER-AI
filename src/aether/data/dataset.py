"""PyTorch next-token training dataset built from tokenized documents."""

from __future__ import annotations

from collections.abc import Iterable

import torch
from torch.utils.data import Dataset

from aether.data.corpus import TextDocument
from aether.tokenizer import ByteLevelBPETokenizer


class NextTokenDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Non-overlapping fixed-length next-token examples.

    Windows are created independently per document, so an example never
    crosses a document boundary. Incomplete trailing windows are discarded.
    """

    def __init__(
        self,
        documents: Iterable[TextDocument],
        tokenizer: ByteLevelBPETokenizer,
        sequence_length: int,
        stride: int | None = None,
    ) -> None:
        if sequence_length <= 0:
            raise ValueError("sequence_length must be positive")
        self.sequence_length = sequence_length
        self.stride = sequence_length if stride is None else stride
        if self.stride <= 0:
            raise ValueError("stride must be positive")

        self._examples: list[tuple[list[int], list[int]]] = []
        for document in documents:
            token_ids = tokenizer.encode(document.text)
            for start in range(0, len(token_ids) - sequence_length, self.stride):
                window = token_ids[start : start + sequence_length + 1]
                if len(window) == sequence_length + 1:
                    self._examples.append((window[:-1], window[1:]))

    def __len__(self) -> int:
        return len(self._examples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        inputs, targets = self._examples[index]
        return torch.tensor(inputs, dtype=torch.long), torch.tensor(targets, dtype=torch.long)
