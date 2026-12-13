# AETHER local text-data pipeline

The first data pipeline intentionally reads local UTF-8 `.txt` files only. It does not download datasets or assume that text found online is free to use.

## Prepare a corpus

1. Create a local folder such as `data/raw/` (the corpus itself should remain out of Git unless there is a clear reason and permission to publish it).
2. Add UTF-8 `.txt` documents. Nested folders are supported.
3. Keep a separate provenance record for each source: title or description, original URL or creator, license or written permission, access date, and any attribution requirements.
4. Only use material you created, have permission to use, or whose license clearly allows the intended use. Do not include private messages, personal records, confidential material, or sensitive personal information.

The loader ignores empty files and files that do not end in `.txt`. It raises an error if the folder is missing or contains no non-empty text files.

## Load and split documents

```python
from aether.data import load_text_documents, split_documents

all_documents = load_text_documents("data/raw")
train_documents, validation_documents = split_documents(
    all_documents,
    validation_fraction=0.1,
    seed=42,
)
```

Splitting happens at the document level to prevent text from the same file appearing in both sets. At least two non-empty documents are required. The seed makes the split reproducible.

## Train tokenizer and create next-token examples

Train the tokenizer on the training documents only, not the validation documents. This keeps validation data held out from tokenizer training as well as later model training.

```python
from aether.data import NextTokenDataset
from aether.tokenizer import ByteLevelBPETokenizer

# Train the tokenizer using only training text.
tokenizer = ByteLevelBPETokenizer.train(
    (document.text for document in train_documents),
    vocab_size=8192,
)

train_dataset = NextTokenDataset(train_documents, tokenizer, sequence_length=256)
validation_dataset = NextTokenDataset(
    validation_documents,
    tokenizer,
    sequence_length=256,
)
```

Each dataset item is a pair of `torch.long` tensors: input token IDs and the same sequence shifted by one token as next-token targets. Windows are created independently within each document; incomplete trailing windows are discarded. The default stride equals the sequence length, so windows do not overlap.

Before constructing the model, set its `vocab_size` to exactly `tokenizer.vocab_size`. Small corpora may produce fewer tokens than the requested maximum.

## Current limitations

This is a local baseline, not a complete data governance or training system. It does not deduplicate near-identical documents, inspect file formats other than `.txt`, download or verify licenses, filter quality, or create packed/sharded datasets. The project does not ship a training corpus. Training-loop, checkpointing, and benchmark work remain separate milestones.
