# AETHER byte-level BPE tokenizer

AETHER's first tokenizer is a small, pure-Python byte-level BPE implementation.

## Design

- The initial vocabulary contains all 256 possible byte values.
- Training learns frequent adjacent byte-token pairs and appends merged tokens.
- Encoding starts from UTF-8 bytes and applies learned merges in training order.
- Decoding concatenates token bytes and converts them back to UTF-8.
- Unseen words and Unicode characters remain representable through byte fallback; there is no unknown-word token.

## Train and use

```python
from aether.tokenizer.bpe import ByteLevelBPETokenizer

tokenizer = ByteLevelBPETokenizer.train(
    ["A small example corpus.", "A second example sentence."],
    vocab_size=8192,
)
tokenizer.save("tokenizer.json")

tokenizer = ByteLevelBPETokenizer.load("tokenizer.json")
token_ids = tokenizer.encode("Hello, AETHER!")
text = tokenizer.decode(token_ids)
```

The trained vocabulary may be smaller than the requested maximum when the corpus does not contain enough repeated pairs. **The model configuration's `model.vocab_size` must equal `tokenizer.vocab_size` before training the model.** The current tiny model config is a starter value and is not automatically updated by tokenizer training.

## Current limitations

This is an intentionally straightforward baseline, not a drop-in reproduction of GPT-2's tokenizer. It merges across the raw UTF-8 byte stream and does not yet include regex pre-tokenization, special tokens, streaming training, or optimized data structures. Large-corpus training will need performance work later.
