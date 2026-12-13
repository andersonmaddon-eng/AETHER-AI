# AETHER initial training workflow

This is the first small next-token training loop for the tiny prototype. It is intended to validate that the model, tokenizer, and local data pipeline connect correctly. It does not make the model a capable assistant and does not establish performance benchmarks.

## Prepare data

Follow [DATA.md](DATA.md) to create a local UTF-8 text corpus, record source and license provenance, and split whole documents into training and validation sets. Only use text you created or are authorized to use. Train the tokenizer on training documents only.

## Run a small training job

```python
from aether.data import NextTokenDataset, load_text_documents, split_documents
from aether.model import AetherTransformer, load_config
from aether.tokenizer import ByteLevelBPETokenizer
from aether.training import TrainingConfig, train_language_model

all_documents = load_text_documents("data/raw")
train_documents, validation_documents = split_documents(all_documents, seed=42)
tokenizer = ByteLevelBPETokenizer.train(
    (document.text for document in train_documents),
    vocab_size=8192,
)
tokenizer.save("artifacts/tokenizer.json")

model_config = load_config("configs/model/tiny.yaml")
# The tokenizer may learn fewer than 8192 tokens. Always use its actual size.
from dataclasses import replace
model_config = replace(model_config, vocab_size=tokenizer.vocab_size)
model = AetherTransformer(model_config)

train_dataset = NextTokenDataset(train_documents, tokenizer, model_config.context_length)
validation_dataset = NextTokenDataset(
    validation_documents, tokenizer, model_config.context_length
)
history = train_language_model(
    model,
    tokenizer,
    train_dataset,
    validation_dataset,
    TrainingConfig(epochs=1, batch_size=2, device="auto"),
    checkpoint_path="checkpoints/aether-tiny.pt",
)
print(history)
```

The trainer selects CUDA when available, then Apple MPS, otherwise CPU. You can explicitly set `device="cpu"` for a predictable local run. The first run should use a tiny corpus and one epoch; training time depends on the local machine and corpus size.

## Checkpoints

The checkpoint contains model and optimizer state dictionaries, epoch, tokenizer vocabulary size, training settings, and per-epoch training/validation loss. Keep the tokenizer JSON alongside the checkpoint: token IDs only have meaning with the exact tokenizer that created them. Checkpoints and datasets should remain local and should not be committed to Git.

## Current limitations

- No resume-from-checkpoint command or learning-rate scheduler yet.
- No mixed precision, gradient accumulation, distributed training, or streaming data.
- No special-token or padding-mask logic; the dataset uses fixed-length next-token windows.
- No benchmark suite is included; benchmark work remains deferred until the model setup is complete.
- The trainer reports loss as a pipeline diagnostic, not a claim of model quality.
