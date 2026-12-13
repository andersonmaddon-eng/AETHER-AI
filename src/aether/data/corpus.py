"""Local text-corpus loading and deterministic document splitting."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class TextDocument:
    """A UTF-8 text document and the path it was loaded from."""

    source: Path
    text: str


def load_text_documents(directory: str | Path) -> list[TextDocument]:
    """Load non-empty ``.txt`` files recursively in stable path order."""
    root = Path(directory)
    if not root.exists():
        raise FileNotFoundError(f"Corpus directory does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Corpus path is not a directory: {root}")

    documents: list[TextDocument] = []
    for path in sorted(root.rglob("*.txt"), key=lambda item: item.as_posix().casefold()):
        text = path.read_text(encoding="utf-8").strip()
        if text:
            documents.append(TextDocument(source=path, text=text))
    if not documents:
        raise ValueError(f"No non-empty .txt documents found in {root}")
    return documents


def split_documents(
    documents: list[TextDocument],
    validation_fraction: float = 0.1,
    seed: int = 42,
) -> tuple[list[TextDocument], list[TextDocument]]:
    """Split whole documents into train and validation sets reproducibly.

    At least two non-empty documents are required so validation data can be
    held out without leaking portions of the same document across the split.
    """
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1")
    if len(documents) < 2:
        raise ValueError("At least two documents are required for a document-level split")

    indices = list(range(len(documents)))
    random.Random(seed).shuffle(indices)
    validation_count = min(len(documents) - 1, max(1, round(len(documents) * validation_fraction)))
    validation_indices = set(indices[:validation_count])
    train = [doc for index, doc in enumerate(documents) if index not in validation_indices]
    validation = [doc for index, doc in enumerate(documents) if index in validation_indices]
    return train, validation
