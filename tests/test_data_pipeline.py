from pathlib import Path

import pytest
import torch

from aether.data.corpus import TextDocument, load_text_documents, split_documents
from aether.data.dataset import NextTokenDataset
from aether.tokenizer import ByteLevelBPETokenizer


def _documents(count: int = 4) -> list[TextDocument]:
    return [
        TextDocument(source=Path(f"doc-{index}.txt"), text=f"document {index} has enough text")
        for index in range(count)
    ]


def test_load_text_documents_recursively_and_ignore_empty_or_other_files(tmp_path: Path) -> None:
    (tmp_path / "nested").mkdir()
    (tmp_path / "b.txt").write_text(" second document ", encoding="utf-8")
    (tmp_path / "nested" / "a.txt").write_text("first document", encoding="utf-8")
    (tmp_path / "empty.txt").write_text("  \n", encoding="utf-8")
    (tmp_path / "ignored.md").write_text("not loaded", encoding="utf-8")

    documents = load_text_documents(tmp_path)

    assert [document.text for document in documents] == ["second document", "first document"]


def test_load_text_documents_reports_missing_or_empty_corpus(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_text_documents(tmp_path / "missing")
    with pytest.raises(ValueError, match="No non-empty"):
        load_text_documents(tmp_path)


def test_split_documents_is_deterministic_and_keeps_documents_disjoint() -> None:
    documents = _documents()
    train_a, validation_a = split_documents(documents, seed=17)
    train_b, validation_b = split_documents(documents, seed=17)

    assert train_a == train_b
    assert validation_a == validation_b
    assert set(train_a).isdisjoint(validation_a)
    assert len(train_a) + len(validation_a) == len(documents)


def test_split_documents_requires_two_documents_and_valid_fraction() -> None:
    with pytest.raises(ValueError, match="At least two"):
        split_documents(_documents(1))
    with pytest.raises(ValueError, match="between 0 and 1"):
        split_documents(_documents(), validation_fraction=0.0)


def test_next_token_dataset_returns_shifted_long_tensors() -> None:
    tokenizer = ByteLevelBPETokenizer.train(["abcdefghij"], vocab_size=256)
    documents = [TextDocument(source=Path("sample.txt"), text="abcdefghij")]
    dataset = NextTokenDataset(documents, tokenizer, sequence_length=4)

    inputs, targets = dataset[0]

    assert len(dataset) == 2
    assert inputs.dtype == torch.long
    assert targets.dtype == torch.long
    assert torch.equal(inputs[1:], targets[:-1])


def test_next_token_dataset_never_joins_document_boundaries() -> None:
    tokenizer = ByteLevelBPETokenizer.train(["aaaa", "zzzz"], vocab_size=256)
    documents = [
        TextDocument(source=Path("a.txt"), text="aaaa"),
        TextDocument(source=Path("z.txt"), text="zzzz"),
    ]
    dataset = NextTokenDataset(documents, tokenizer, sequence_length=3)

    assert len(dataset) == 2
