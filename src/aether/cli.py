"""Command-line entry point for AETHER's local train and generate workflow."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from typing import Sequence

from aether.data import NextTokenDataset, load_text_documents, split_documents
from aether.inference import generate_text, load_checkpoint
from aether.model import AetherTransformer, load_config
from aether.tokenizer import ByteLevelBPETokenizer
from aether.training import TrainingConfig, train_language_model


def build_parser() -> argparse.ArgumentParser:
    """Build the AETHER command-line argument parser."""
    parser = argparse.ArgumentParser(prog="aether", description="AETHER local model workflow")
    commands = parser.add_subparsers(dest="command", required=True)

    train = commands.add_parser("train", help="train a tiny model from local .txt documents")
    train.add_argument("--data", type=Path, default=Path("data/corpus"))
    train.add_argument("--config", type=Path, default=Path("configs/model/tiny.yaml"))
    train.add_argument("--tokenizer", type=Path, default=Path("artifacts/tokenizer.json"))
    train.add_argument("--checkpoint", type=Path, default=Path("checkpoints/aether-latest.pt"))
    train.add_argument("--vocab-size", type=int, default=512)
    train.add_argument("--validation-fraction", type=float, default=0.1)
    train.add_argument("--epochs", type=int, default=1)
    train.add_argument("--batch-size", type=int, default=4)
    train.add_argument("--learning-rate", type=float, default=3e-4)
    train.add_argument("--weight-decay", type=float, default=0.01)
    train.add_argument("--gradient-clip", type=float, default=1.0)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    train.add_argument("--num-workers", type=int, default=0)

    generate = commands.add_parser("generate", help="generate text from a saved checkpoint")
    generate.add_argument("--prompt", required=True)
    generate.add_argument("--config", type=Path, default=Path("configs/model/tiny.yaml"))
    generate.add_argument("--tokenizer", type=Path, default=Path("artifacts/tokenizer.json"))
    generate.add_argument("--checkpoint", type=Path, default=Path("checkpoints/aether-latest.pt"))
    generate.add_argument("--max-new-tokens", type=int, default=50)
    generate.add_argument("--temperature", type=float, default=1.0)
    generate.add_argument("--top-k", type=int, default=20)
    generate.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    return parser


def _train(args: argparse.Namespace) -> int:
    documents = load_text_documents(args.data)
    train_documents, validation_documents = split_documents(
        documents,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
    )

    # Learn tokenizer merges only from the training split to avoid validation leakage.
    tokenizer = ByteLevelBPETokenizer.train(
        (document.text for document in train_documents),
        vocab_size=args.vocab_size,
    )
    args.tokenizer.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(args.tokenizer)

    base_config = load_config(args.config)
    model_config = replace(base_config, vocab_size=tokenizer.vocab_size)
    train_dataset = NextTokenDataset(
        train_documents, tokenizer, sequence_length=model_config.context_length
    )
    validation_dataset = NextTokenDataset(
        validation_documents, tokenizer, sequence_length=model_config.context_length
    )
    if len(train_dataset) == 0 or len(validation_dataset) == 0:
        raise ValueError(
            "The train and validation splits must each contain at least "
            f"{model_config.context_length + 1} tokens in a document. "
            "Add longer documents or use a smaller context_length in the model config."
        )

    model = AetherTransformer(model_config)
    settings = TrainingConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        gradient_clip=args.gradient_clip,
        seed=args.seed,
        device=args.device,
        num_workers=args.num_workers,
    )
    history = train_language_model(
        model,
        tokenizer,
        train_dataset,
        validation_dataset,
        config=settings,
        checkpoint_path=args.checkpoint,
    )

    print(f"Tokenizer saved: {args.tokenizer} ({tokenizer.vocab_size} tokens)")
    print(f"Checkpoint saved: {args.checkpoint}")
    for item in history:
        print(
            f"epoch {int(item['epoch'])}: "
            f"train_loss={item['train_loss']:.4f}, "
            f"validation_loss={item['validation_loss']:.4f}"
        )
    print("Training run complete. This is a pipeline check, not a model-quality result.")
    return 0


def _generate(args: argparse.Namespace) -> int:
    tokenizer = ByteLevelBPETokenizer.load(args.tokenizer)
    model_config = replace(load_config(args.config), vocab_size=tokenizer.vocab_size)
    model = AetherTransformer(model_config)
    load_checkpoint(model, tokenizer, args.checkpoint, device=args.device)
    result = generate_text(
        model,
        tokenizer,
        args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
    )
    print(result)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run a local AETHER command and return its process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "train":
            return _train(args)
        if args.command == "generate":
            return _generate(args)
    except (FileNotFoundError, NotADirectoryError, ValueError, RuntimeError) as error:
        parser.exit(2, f"aether: error: {error}\n")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
