"""Configuration objects and YAML loading for AETHER models."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml


@dataclass(frozen=True, slots=True)
class TransformerConfig:
    """Validated dimensions and options for a decoder-only Transformer."""

    vocab_size: int
    context_length: int
    d_model: int
    n_layers: int
    n_heads: int
    dropout: float = 0.0
    bias: bool = False

    def __post_init__(self) -> None:
        for field_name in ("vocab_size", "context_length", "d_model", "n_layers", "n_heads"):
            if getattr(self, field_name) <= 0:
                raise ValueError(f"{field_name} must be a positive integer")
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in the range [0.0, 1.0)")

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "TransformerConfig":
        """Build a config from the model section of a YAML mapping."""
        return cls(
            vocab_size=int(values["vocab_size"]),
            context_length=int(values["context_length"]),
            d_model=int(values["d_model"]),
            n_layers=int(values["n_layers"]),
            n_heads=int(values["n_heads"]),
            dropout=float(values.get("dropout", 0.0)),
            bias=bool(values.get("bias", False)),
        )


def load_config(path: str | Path) -> TransformerConfig:
    """Load the model section from a YAML configuration file."""
    with Path(path).open("r", encoding="utf-8") as config_file:
        document = yaml.safe_load(config_file)
    if not isinstance(document, dict) or not isinstance(document.get("model"), dict):
        raise ValueError("Configuration must contain a 'model' mapping")
    model_values = document["model"]
    if model_values.get("architecture") != "decoder_only_transformer":
        raise ValueError("Only 'decoder_only_transformer' is currently supported")
    return TransformerConfig.from_mapping(model_values)
