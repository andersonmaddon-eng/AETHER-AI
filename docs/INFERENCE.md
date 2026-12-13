# AETHER Inference (Initial)

AETHER includes a minimal local inference path for inspecting a checkpoint
created by the initial training loop. This is an early research utility, not a
production serving system or evidence that the model is capable or useful.

## Load a checkpoint and generate text

After training, save the tokenizer beside the checkpoint:

```python
from dataclasses import replace

from aether.inference import generate_text, load_checkpoint
from aether.model import AetherTransformer, load_config
from aether.tokenizer import ByteLevelBPETokenizer

tokenizer = ByteLevelBPETokenizer.load("artifacts/tokenizer.json")
config = load_config("configs/model/tiny.yaml")

# The model vocabulary must exactly match the saved tokenizer.
config = replace(config, vocab_size=tokenizer.vocab_size)

model = AetherTransformer(config)
load_checkpoint(model, tokenizer, "checkpoints/aether-latest.pt", device="auto")

print(generate_text(model, tokenizer, "AETHER", max_new_tokens=40, top_k=20))
```

The checkpoint loader checks its format and tokenizer vocabulary before
restoring model weights. It uses PyTorch's restricted weights-only loading
mode. The model architecture/configuration still needs to match the checkpoint;
a state-dictionary mismatch is reported by PyTorch.

## Generation options

- `max_new_tokens`: maximum number of continuation tokens.
- `temperature`: positive sampling temperature; lower values concentrate
  probability on higher-scoring tokens.
- `top_k`: optionally restrict sampling to the highest-scoring K tokens.

The prompt is included in the returned string. Generation crops the input to
the model's configured context length on each step. The initial tokenizer and
model do not define an end-of-sequence token, so generation always continues
until `max_new_tokens` is reached.

## Current limitations

- No chat template, stop sequences, streaming, batching, or serving API.
- No checkpoint-resume workflow yet; loading restores model weights only.
- No claim of model quality, instruction following, or general intelligence.
- No benchmarks are part of this milestone.
