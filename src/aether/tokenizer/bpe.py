"""A small, deterministic byte-level BPE tokenizer.

This is an educational first implementation. It operates on UTF-8 bytes
without a language-specific pre-tokenizer, so it can represent arbitrary
Unicode text and does not require an unknown-token ID.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Iterable


class ByteLevelBPETokenizer:
    """Trainable byte-level BPE tokenizer with a guaranteed 256-byte base."""

    def __init__(self, merges: list[tuple[int, int]] | None = None) -> None:
        self.merges = list(merges or [])
        self._tokens: list[bytes] = [bytes([value]) for value in range(256)]
        for left, right in self.merges:
            if left >= len(self._tokens) or right >= len(self._tokens):
                raise ValueError("Merge refers to a token that has not been defined")
            self._tokens.append(self._tokens[left] + self._tokens[right])
        self._merge_ranks = {pair: rank for rank, pair in enumerate(self.merges)}

    @property
    def vocab_size(self) -> int:
        return len(self._tokens)

    @classmethod
    def train(
        cls,
        texts: Iterable[str],
        vocab_size: int = 8192,
        min_frequency: int = 2,
    ) -> "ByteLevelBPETokenizer":
        """Learn frequent adjacent byte-token pairs from an iterable of texts."""
        if vocab_size < 256:
            raise ValueError("vocab_size must be at least 256 for byte fallback")
        if min_frequency < 1:
            raise ValueError("min_frequency must be at least 1")

        sequences = [list(text.encode("utf-8")) for text in texts]
        merges: list[tuple[int, int]] = []
        next_token_id = 256

        while next_token_id < vocab_size:
            pair_counts: Counter[tuple[int, int]] = Counter()
            for sequence in sequences:
                pair_counts.update(zip(sequence, sequence[1:]))

            if not pair_counts:
                break
            best_pair, frequency = min(
                pair_counts.items(), key=lambda item: (-item[1], item[0])
            )
            if frequency < min_frequency:
                break

            left, right = best_pair
            merged_sequences: list[list[int]] = []
            for sequence in sequences:
                merged: list[int] = []
                index = 0
                while index < len(sequence):
                    if (
                        index + 1 < len(sequence)
                        and sequence[index] == left
                        and sequence[index + 1] == right
                    ):
                        merged.append(next_token_id)
                        index += 2
                    else:
                        merged.append(sequence[index])
                        index += 1
                merged_sequences.append(merged)

            sequences = merged_sequences
            merges.append(best_pair)
            next_token_id += 1

        return cls(merges)

    def encode(self, text: str) -> list[int]:
        """Encode text into token IDs; every UTF-8 byte is representable."""
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        token_ids = list(text.encode("utf-8"))
        for left, right in self.merges:
            merged_id = 256 + self._merge_ranks[(left, right)]
            merged: list[int] = []
            index = 0
            while index < len(token_ids):
                if (
                    index + 1 < len(token_ids)
                    and token_ids[index] == left
                    and token_ids[index + 1] == right
                ):
                    merged.append(merged_id)
                    index += 2
                else:
                    merged.append(token_ids[index])
                    index += 1
            token_ids = merged
        return token_ids

    def decode(self, token_ids: Iterable[int]) -> str:
        """Decode token IDs to text, replacing malformed UTF-8 sequences."""
        output = bytearray()
        for token_id in token_ids:
            if not isinstance(token_id, int) or isinstance(token_id, bool):
                raise TypeError("token IDs must be integers")
            if token_id < 0 or token_id >= self.vocab_size:
                raise ValueError(f"token ID {token_id} is outside the vocabulary")
            output.extend(self._tokens[token_id])
        return output.decode("utf-8", errors="replace")

    def save(self, path: str | Path) -> None:
        """Save the learned merge rules in a portable JSON format."""
        document = {
            "format": "aether-byte-bpe-v1",
            "byte_fallback": True,
            "merges": [list(pair) for pair in self.merges],
        }
        with Path(path).open("w", encoding="utf-8") as output_file:
            json.dump(document, output_file, ensure_ascii=False, indent=2)
            output_file.write("\n")

    @classmethod
    def load(cls, path: str | Path) -> "ByteLevelBPETokenizer":
        """Load merge rules saved by :meth:`save`."""
        with Path(path).open("r", encoding="utf-8") as input_file:
            document = json.load(input_file)
        if document.get("format") != "aether-byte-bpe-v1":
            raise ValueError("Unsupported tokenizer file format")
        if document.get("byte_fallback") is not True:
            raise ValueError("Tokenizer file must enable byte fallback")
        raw_merges = document.get("merges")
        if not isinstance(raw_merges, list):
            raise ValueError("Tokenizer file must contain a merges list")
        merges: list[tuple[int, int]] = []
        for pair in raw_merges:
            if (
                not isinstance(pair, list)
                or len(pair) != 2
                or any(not isinstance(value, int) or isinstance(value, bool) for value in pair)
                or any(value < 0 or value >= 256 + len(merges) for value in pair)
            ):
                raise ValueError("Tokenizer file contains an invalid merge")
            merges.append((pair[0], pair[1]))
        return cls(merges)
