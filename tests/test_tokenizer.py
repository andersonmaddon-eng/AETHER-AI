"""Tests for AETHER's byte-level BPE tokenizer."""

import pytest

from aether.tokenizer.bpe import ByteLevelBPETokenizer


def test_byte_fallback_round_trips_unseen_unicode_text() -> None:
    tokenizer = ByteLevelBPETokenizer.train(["hello hello"], vocab_size=270)
    text = "Hello, 世界 🌍 — unseen!"
    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_training_learns_merges_and_reduces_repeated_text() -> None:
    tokenizer = ByteLevelBPETokenizer.train(["abababab"] * 4, vocab_size=260)
    assert tokenizer.vocab_size > 256
    assert len(tokenizer.encode("abababab")) < len("abababab".encode("utf-8"))


def test_save_and_load_preserve_encoding(tmp_path) -> None:
    tokenizer = ByteLevelBPETokenizer.train(["repeat repeat repeat"], vocab_size=280)
    path = tmp_path / "tokenizer.json"
    tokenizer.save(path)
    loaded = ByteLevelBPETokenizer.load(path)
    assert loaded.encode("repeat and new 🛰️") == tokenizer.encode("repeat and new 🛰️")
    assert loaded.decode(loaded.encode("repeat and new 🛰️")) == "repeat and new 🛰️"


def test_vocab_must_include_byte_alphabet() -> None:
    with pytest.raises(ValueError, match="at least 256"):
        ByteLevelBPETokenizer.train(["text"], vocab_size=255)


def test_invalid_token_ids_are_rejected() -> None:
    tokenizer = ByteLevelBPETokenizer()
    with pytest.raises(ValueError, match="outside the vocabulary"):
        tokenizer.decode([tokenizer.vocab_size])


def test_empty_corpus_still_has_byte_fallback() -> None:
    tokenizer = ByteLevelBPETokenizer.train([], vocab_size=300)
    assert tokenizer.vocab_size == 256
    assert tokenizer.decode(tokenizer.encode("🧠")) == "🧠"
