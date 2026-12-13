# Local AETHER Workflow

This guide runs the initial prototype entirely from local files. It does not
download a dataset, use a paid service, or imply that the resulting tiny model
is a capable assistant.

## 1. Install the project

From the repository root in PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Install a PyTorch build appropriate for the computer from the official PyTorch
installation selector if the default package installation is not suitable.

## 2. Prepare local text files

Create `data/corpus/` and place at least two reasonably long UTF-8 `.txt`
documents inside it. Use text you wrote or are authorized to use. Avoid
private or sensitive material. Documents are split as whole files into
training and validation sets, and tokenizer merges are learned only from the
training split.

The initial dataset uses fixed, non-overlapping windows. Each split needs at
least one document with more than `context_length` tokens. The starter
configuration uses a context length of 256, so short sample files will need a
smaller context length in a separate prototype config.

## 3. Run the training pipeline

```powershell
aether train --data data/corpus --config configs/model/tiny.yaml --device auto
```

The first workflow defaults to a 512-token tokenizer vocabulary to keep the
pure-Python BPE training process modest. It saves:

- `artifacts/tokenizer.json`
- `checkpoints/aether-latest.pt`

You can adjust the run with `--epochs`, `--batch-size`, `--learning-rate`,
`--vocab-size`, and `--device`. The configured model vocabulary is
automatically replaced with the exact vocabulary size of the trained
tokenizer.

## 4. Generate a continuation

```powershell
aether generate --prompt "AETHER is" --max-new-tokens 40 --top-k 20
```

The initial model has no end-of-sequence token or chat template, so it
generates exactly the requested maximum number of new tokens. Output from an
untrained or minimally trained prototype may be incoherent.

## 5. Run the tests

```powershell
python -m pytest
```

The tests are included in the repository. They should be run in a local
environment before treating this workflow as validated.

## Important limitations

- This is a tiny pipeline prototype, not a production training recipe.
- The pure-Python BPE trainer is intentionally simple and can be slow on large
  corpora. Start with a small, authorized text collection.
- The model is not instruction-tuned and should not be expected to behave like
  a conversational assistant.
- Training checkpoints and tokenizer artifacts are local outputs and should
  not be committed unless intentionally reviewed.
- No benchmark work is included; benchmarks remain deferred until the model is
  fully set up.
