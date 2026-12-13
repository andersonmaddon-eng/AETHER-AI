"""Tests for AETHER checkpoint loading and basic text generation."""

from pathlib import Path

import pytest
import torch

from aether.inference import generate_text, load_checkpoint
from aether.model import AetherTransformer, TransformerConfig
from aether.tokenizer import ByteLevelBPETokenizer


def _components():
    tokenizer = ByteLevelBPETokenizer()
    config = TransformerConfig(
        vocab_size=tokenizer.vocab_size,
        context_length=8,
        d_model=16,
        n_layers=1,
        n_heads=2,
        dropout=0.0,
    )
    return tokenizer, AetherTransformer(config)


def _save_checkpoint(path: Path, model: AetherTransformer, vocab_size: int) -> None:
    torch.save(
        {
            "format": "aether-training-checkpoint-v1",
            "epoch": 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": {},
            "tokenizer_vocab_size": vocab_size,
            "training_config": {},
            "history": [],
        },
        path,
    )


def test_load_checkpoint_restores_model_weights(tmp_path: Path) -> None:
    tokenizer, source_model = _components()
    checkpoint_path = tmp_path / "model.pt"
    _save_checkpoint(checkpoint_path, source_model, tokenizer.vocab_size)
    _, restored_model = _components()

    load_checkpoint(restored_model, tokenizer, checkpoint_path, device="cpu")

    for expected, actual in zip(source_model.parameters(), restored_model.parameters()):
        torch.testing.assert_close(expected, actual)


def test_load_checkpoint_rejects_tokenizer_vocabulary_mismatch(tmp_path: Path) -> None:
    tokenizer, model = _components()
    checkpoint_path = tmp_path / "model.pt"
    _save_checkpoint(checkpoint_path, model, tokenizer.vocab_size + 1)

    with pytest.raises(ValueError, match="Checkpoint/tokenizer vocabulary mismatch"):
        load_checkpoint(model, tokenizer, checkpoint_path, device="cpu")


def test_load_checkpoint_rejects_unknown_format(tmp_path: Path) -> None:
    tokenizer, model = _components()
    checkpoint_path = tmp_path / "model.pt"
    torch.save({"format": "unknown"}, checkpoint_path)

    with pytest.raises(ValueError, match="Unsupported AETHER checkpoint format"):
        load_checkpoint(model, tokenizer, checkpoint_path, device="cpu")


def test_generate_text_preserves_prompt_and_adds_requested_tokens() -> None:
    torch.manual_seed(3)
    tokenizer, model = _components()

    result = generate_text(
        model,
        tokenizer,
        "AETHER",
        max_new_tokens=3,
        temperature=1.0,
        top_k=1,
    )

    assert result.startswith("AETHER")
    assert len(tokenizer.encode(result)) == len(tokenizer.encode("AETHER")) + 3


def test_generate_text_restores_training_mode() -> None:
    tokenizer, model = _components()
    model.train()

    generate_text(model, tokenizer, "test", max_new_tokens=1, top_k=1)

    assert model.training


def test_generate_text_validates_prompt_and_options() -> None:
    tokenizer, model = _components()

    with pytest.raises(ValueError, match="at least one token"):
        generate_text(model, tokenizer, "", max_new_tokens=1)
    with pytest.raises(ValueError, match="greater than zero"):
        generate_text(model, tokenizer, "hello", temperature=0)
    with pytest.raises(ValueError, match="top_k must be positive"):
        generate_text(model, tokenizer, "hello", top_k=0)
