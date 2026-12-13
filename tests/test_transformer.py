"""Tests for the initial AETHER decoder-only Transformer."""

from pathlib import Path

import pytest
import torch

from aether.model import AetherTransformer, TransformerConfig, load_config


@pytest.fixture
def tiny_config() -> TransformerConfig:
    return TransformerConfig(
        vocab_size=32, context_length=8, d_model=16, n_layers=2, n_heads=4, dropout=0.0
    )


def test_forward_output_shape(tiny_config: TransformerConfig) -> None:
    model = AetherTransformer(tiny_config)
    token_ids = torch.randint(0, tiny_config.vocab_size, (2, 5))
    assert model(token_ids).shape == (2, 5, tiny_config.vocab_size)


def test_future_tokens_do_not_change_earlier_logits(tiny_config: TransformerConfig) -> None:
    torch.manual_seed(7)
    model = AetherTransformer(tiny_config).eval()
    prefix = torch.tensor([[1, 2, 3]])
    extended = torch.tensor([[1, 2, 3, 4, 5]])
    with torch.no_grad():
        prefix_logits = model(prefix)
        extended_logits = model(extended)
    torch.testing.assert_close(prefix_logits, extended_logits[:, :3, :])


def test_rejects_sequence_longer_than_context(tiny_config: TransformerConfig) -> None:
    model = AetherTransformer(tiny_config)
    with pytest.raises(ValueError, match="exceeds context length"):
        model(torch.zeros((1, 9), dtype=torch.long))


def test_rejects_invalid_token_id(tiny_config: TransformerConfig) -> None:
    model = AetherTransformer(tiny_config)
    with pytest.raises(ValueError, match="outside the configured vocabulary"):
        model(torch.tensor([[0, tiny_config.vocab_size]]))


def test_config_loader_reads_tiny_yaml() -> None:
    config_path = Path(__file__).parents[1] / "configs" / "model" / "tiny.yaml"
    config = load_config(config_path)
    assert (config.vocab_size, config.context_length, config.d_model) == (8192, 256, 128)
    assert (config.n_layers, config.n_heads) == (4, 4)


def test_config_requires_head_divisibility() -> None:
    with pytest.raises(ValueError, match="divisible"):
        TransformerConfig(
            vocab_size=32, context_length=8, d_model=15, n_layers=2, n_heads=4
        )
