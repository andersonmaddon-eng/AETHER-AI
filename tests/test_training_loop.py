from pathlib import Path

import pytest
import torch

from aether.data.corpus import TextDocument
from aether.data.dataset import NextTokenDataset
from aether.model.config import TransformerConfig
from aether.model.transformer import AetherTransformer
from aether.tokenizer import ByteLevelBPETokenizer
from aether.training import TrainingConfig, resolve_device, train_language_model


def _setup_datasets():
    train_texts = ["abcdefghijklmno", "pqrstuvwxyzabcde"]
    validation_texts = ["zyxwvutsrqponml", "nmlkjihgfedcbazy"]
    tokenizer = ByteLevelBPETokenizer.train(train_texts, vocab_size=256)
    train_docs = [
        TextDocument(Path(f"train-{index}.txt"), text)
        for index, text in enumerate(train_texts)
    ]
    validation_docs = [
        TextDocument(Path(f"validation-{index}.txt"), text)
        for index, text in enumerate(validation_texts)
    ]
    train_data = NextTokenDataset(train_docs, tokenizer, sequence_length=4)
    validation_data = NextTokenDataset(validation_docs, tokenizer, sequence_length=4)
    return tokenizer, train_data, validation_data


def _model(vocab_size: int) -> AetherTransformer:
    config = TransformerConfig(
        vocab_size=vocab_size,
        context_length=4,
        d_model=8,
        n_layers=1,
        n_heads=2,
        dropout=0.0,
    )
    return AetherTransformer(config)


def test_training_runs_one_cpu_epoch_and_saves_checkpoint(tmp_path: Path) -> None:
    tokenizer, train_data, validation_data = _setup_datasets()
    model = _model(tokenizer.vocab_size)
    checkpoint = tmp_path / "nested" / "model.pt"

    history = train_language_model(
        model,
        tokenizer,
        train_data,
        validation_data,
        TrainingConfig(epochs=1, batch_size=2, device="cpu"),
        checkpoint,
    )

    assert len(history) == 1
    assert history[0]["train_loss"] > 0
    assert history[0]["validation_loss"] > 0
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert saved["format"] == "aether-training-checkpoint-v1"
    assert saved["tokenizer_vocab_size"] == tokenizer.vocab_size
    assert saved["epoch"] == 1


def test_training_rejects_tokenizer_model_vocabulary_mismatch(tmp_path: Path) -> None:
    tokenizer, train_data, validation_data = _setup_datasets()
    model = _model(tokenizer.vocab_size + 1)

    with pytest.raises(ValueError, match="vocabulary mismatch"):
        train_language_model(
            model,
            tokenizer,
            train_data,
            validation_data,
            TrainingConfig(device="cpu"),
            tmp_path / "should-not-exist.pt",
        )
    assert not (tmp_path / "should-not-exist.pt").exists()


def test_training_rejects_empty_dataset(tmp_path: Path) -> None:
    tokenizer, _, validation_data = _setup_datasets()
    model = _model(tokenizer.vocab_size)
    empty_data = NextTokenDataset([], tokenizer, sequence_length=4)

    with pytest.raises(ValueError, match="Training dataset is empty"):
        train_language_model(
            model,
            tokenizer,
            empty_data,
            validation_data,
            TrainingConfig(device="cpu"),
            tmp_path / "unused.pt",
        )


def test_training_config_validates_values() -> None:
    with pytest.raises(ValueError, match="epochs must be positive"):
        TrainingConfig(epochs=0)
    with pytest.raises(ValueError, match="batch_size must be positive"):
        TrainingConfig(batch_size=0)


def test_auto_device_resolves_to_supported_device() -> None:
    assert resolve_device("auto").type in {"cpu", "cuda", "mps"}
