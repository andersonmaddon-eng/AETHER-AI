"""Checkpoint loading and autoregressive text generation for AETHER."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
from torch import nn

from aether.tokenizer import ByteLevelBPETokenizer
from aether.training.loop import resolve_device


CHECKPOINT_FORMAT = "aether-training-checkpoint-v1"


def load_checkpoint(
    model: nn.Module,
    tokenizer: ByteLevelBPETokenizer,
    checkpoint_path: str | Path,
    device: str = "auto",
) -> dict[str, Any]:
    """Load model weights from a training checkpoint after compatibility checks.

    The checkpoint is loaded with PyTorch's restricted weights-only loader.
    The model is moved to the resolved device before its state is restored.
    """
    destination = resolve_device(device)
    checkpoint = torch.load(
        Path(checkpoint_path),
        map_location=destination,
        weights_only=True,
    )
    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint must contain a mapping")
    if checkpoint.get("format") != CHECKPOINT_FORMAT:
        raise ValueError("Unsupported AETHER checkpoint format")
    if checkpoint.get("tokenizer_vocab_size") != tokenizer.vocab_size:
        raise ValueError(
            "Checkpoint/tokenizer vocabulary mismatch: "
            f"checkpoint has {checkpoint.get('tokenizer_vocab_size')}, "
            f"tokenizer has {tokenizer.vocab_size}"
        )

    model_config = getattr(model, "config", None)
    model_vocab_size = getattr(model_config, "vocab_size", None)
    if model_vocab_size != tokenizer.vocab_size:
        raise ValueError(
            "Model/tokenizer vocabulary mismatch: "
            f"model has {model_vocab_size}, tokenizer has {tokenizer.vocab_size}"
        )

    state_dict = checkpoint.get("model_state_dict")
    if not isinstance(state_dict, dict):
        raise ValueError("Checkpoint does not contain a model state dictionary")

    model.to(destination)
    model.load_state_dict(state_dict, strict=True)
    return checkpoint


def generate_text(
    model: nn.Module,
    tokenizer: ByteLevelBPETokenizer,
    prompt: str,
    max_new_tokens: int = 50,
    temperature: float = 1.0,
    top_k: int | None = None,
) -> str:
    """Generate a continuation using autoregressive next-token sampling.

    The prompt is retained in the returned text. At each step, only the
    latest model context window is passed to the Transformer. This baseline
    has no end-of-sequence token, chat template, or streaming interface.
    """
    if not isinstance(prompt, str):
        raise TypeError("prompt must be a string")
    if not isinstance(max_new_tokens, int) or isinstance(max_new_tokens, bool):
        raise TypeError("max_new_tokens must be an integer")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens cannot be negative")
    if not isinstance(temperature, (int, float)) or not math.isfinite(temperature):
        raise ValueError("temperature must be a finite positive number")
    if temperature <= 0:
        raise ValueError("temperature must be greater than zero")
    if top_k is not None:
        if not isinstance(top_k, int) or isinstance(top_k, bool):
            raise TypeError("top_k must be an integer or None")
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if top_k > tokenizer.vocab_size:
            raise ValueError("top_k cannot exceed the tokenizer vocabulary size")

    model_config = getattr(model, "config", None)
    model_vocab_size = getattr(model_config, "vocab_size", None)
    if model_vocab_size != tokenizer.vocab_size:
        raise ValueError(
            "Model/tokenizer vocabulary mismatch: "
            f"model has {model_vocab_size}, tokenizer has {tokenizer.vocab_size}"
        )

    generated = tokenizer.encode(prompt)
    if not generated:
        raise ValueError("prompt must contain at least one token")
    if max_new_tokens == 0:
        return tokenizer.decode(generated)

    model_config = getattr(model, "config", None)
    context_length = getattr(model_config, "context_length", None)
    if not isinstance(context_length, int) or context_length <= 0:
        raise ValueError("model must expose a positive config.context_length")

    try:
        device = next(model.parameters()).device
    except StopIteration as error:
        raise ValueError("model must contain parameters") from error

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for _ in range(max_new_tokens):
                context = generated[-context_length:]
                input_ids = torch.tensor([context], dtype=torch.long, device=device)
                next_token_logits = model(input_ids)[:, -1, :] / float(temperature)
                if top_k is not None:
                    values, _ = torch.topk(next_token_logits, min(top_k, next_token_logits.size(-1)))
                    cutoff = values[:, -1].unsqueeze(-1)
                    next_token_logits = next_token_logits.masked_fill(
                        next_token_logits < cutoff, float("-inf")
                    )
                probabilities = torch.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probabilities, num_samples=1).item()
                generated.append(next_token)
    finally:
        model.train(was_training)

    return tokenizer.decode(generated)
