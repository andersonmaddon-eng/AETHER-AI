"""Tests for the AETHER command-line interface."""

from aether.cli import build_parser


def test_train_command_defaults_to_local_cpu_compatible_workflow() -> None:
    args = build_parser().parse_args(["train"])
    assert args.command == "train"
    assert args.data.as_posix() == "data/corpus"
    assert args.device == "auto"
    assert args.epochs == 1


def test_generate_command_requires_prompt() -> None:
    args = build_parser().parse_args(["generate", "--prompt", "Hello"])
    assert args.command == "generate"
    assert args.prompt == "Hello"
    assert args.max_new_tokens == 50
    assert args.top_k == 20
