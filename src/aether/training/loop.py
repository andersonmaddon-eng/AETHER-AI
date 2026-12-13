"""Small, device-aware next-token language-model training loop."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from aether.tokenizer import ByteLevelBPETokenizer


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    """Conservative settings for the first local training workflow."""

    epochs: int = 1
    batch_size: int = 4
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    gradient_clip: float = 1.0
    seed: int = 42
    device: str = "auto"
    num_workers: int = 0

    def __post_init__(self) -> None:
        if self.epochs <= 0:
            raise ValueError("epochs must be positive")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.weight_decay < 0:
            raise ValueError("weight_decay cannot be negative")
        if self.gradient_clip <= 0:
            raise ValueError("gradient_clip must be positive")
        if self.num_workers < 0:
            raise ValueError("num_workers cannot be negative")


def resolve_device(requested: str = "auto") -> torch.device:
    """Resolve auto to CUDA, then Apple MPS, then CPU; validate explicit devices."""
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if device.type == "mps" and not (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ):
        raise RuntimeError("MPS was requested but is not available")
    if device.type not in {"cpu", "cuda", "mps"}:
        raise ValueError("device must be auto, cpu, cuda, or mps")
    return device


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    gradient_clip: float = 1.0,
) -> float:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_tokens = 0

    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            logits = model(inputs)
            loss = criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
                optimizer.step()

        token_count = targets.numel()
        total_loss += loss.detach().item() * token_count
        total_tokens += token_count

    if total_tokens == 0:
        raise ValueError("DataLoader produced no next-token examples")
    return total_loss / total_tokens


def train_language_model(
    model: nn.Module,
    tokenizer: ByteLevelBPETokenizer,
    train_dataset: Dataset,
    validation_dataset: Dataset,
    config: TrainingConfig | None = None,
    checkpoint_path: str | Path = "checkpoints/aether-latest.pt",
) -> list[dict[str, float]]:
    """Train for a small number of epochs and save the final resumable state.

    The tokenizer vocabulary is checked before any optimizer step. Validation
    runs without gradient tracking, and checkpoint metadata records the
    vocabulary size and training settings used for the run.
    """
    settings = config or TrainingConfig()
    model_config = getattr(model, "config", None)
    model_vocab_size = getattr(model_config, "vocab_size", None)
    if model_vocab_size != tokenizer.vocab_size:
        raise ValueError(
            "Model/tokenizer vocabulary mismatch: "
            f"model has {model_vocab_size}, tokenizer has {tokenizer.vocab_size}"
        )
    if len(train_dataset) == 0:
        raise ValueError("Training dataset is empty; add longer or more training documents")
    if len(validation_dataset) == 0:
        raise ValueError("Validation dataset is empty; add longer validation documents")

    random.seed(settings.seed)
    torch.manual_seed(settings.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(settings.seed)

    device = resolve_device(settings.device)
    model.to(device)
    generator = torch.Generator().manual_seed(settings.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=settings.batch_size,
        shuffle=True,
        num_workers=settings.num_workers,
        generator=generator,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=settings.batch_size,
        shuffle=False,
        num_workers=settings.num_workers,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=settings.learning_rate,
        weight_decay=settings.weight_decay,
    )
    criterion = nn.CrossEntropyLoss()
    history: list[dict[str, float]] = []

    for epoch in range(1, settings.epochs + 1):
        train_loss = _run_epoch(
            model, train_loader, criterion, device, optimizer, settings.gradient_clip
        )
        validation_loss = _run_epoch(model, validation_loader, criterion, device)
        history.append(
            {"epoch": float(epoch), "train_loss": train_loss, "validation_loss": validation_loss}
        )

    destination = Path(checkpoint_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "format": "aether-training-checkpoint-v1",
        "epoch": settings.epochs,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "tokenizer_vocab_size": tokenizer.vocab_size,
        "training_config": {
            "epochs": settings.epochs,
            "batch_size": settings.batch_size,
            "learning_rate": settings.learning_rate,
            "weight_decay": settings.weight_decay,
            "gradient_clip": settings.gradient_clip,
            "seed": settings.seed,
            "device": str(device),
            "num_workers": settings.num_workers,
        },
        "history": history,
    }
    torch.save(checkpoint, destination)
    return history
