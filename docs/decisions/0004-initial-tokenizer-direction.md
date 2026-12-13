# ADR 0004: Initial Tokenizer Direction

- **Status:** Accepted as a research direction; vocabulary and implementation details remain open
- **Date:** 2026-12-12
- **Decision owners:** AETHER project maintainers

## Context

AETHER's initial generative core is planned as a decoder-only Transformer. The model requires a tokenizer to map input text and code into token IDs and to convert generated token IDs back into text.

The project wants efficient handling of common language and programming patterns while remaining robust to uncommon, unfamiliar, or newly encountered words. The final training corpus, supported languages, vocabulary size, and compute constraints have not yet been selected.

## Decision

Investigate a **BPE-based subword tokenizer with a fallback to smaller units (preferably byte-level fallback)**.

The intended behavior is:

- For common, well-represented text and code, use learned BPE vocabulary entries and merges to encode frequent sequences efficiently.
- For rare or unfamiliar strings that are not represented by larger vocabulary entries, split them into smaller subword units; retain a byte-level fallback so valid text can still be represented without requiring a dedicated vocabulary entry for every word.

This is a hybrid behavior within one tokenizer pipeline, not a plan to run two unrelated tokenizers and combine their token IDs.

## Clarification: known and unknown words

BPE does not simply recognize a word as known or unknown. It applies learned merge rules to the input sequence. Common sequences tend to be represented by larger units, while rare sequences are represented by smaller units. With byte fallback, previously unseen text can still be encoded.

The project may compare this design with WordPiece or other subword methods during implementation research. The term "subword fallback" here describes the desired behavior for rare or unfamiliar text; it does not commit the project to a separate WordPiece tokenizer.

## Rationale

- Frequent words and code patterns can be represented compactly.
- Rare or unfamiliar strings can be decomposed instead of failing because a whole word is absent from the vocabulary.
- Byte fallback can improve coverage across unusual spellings, identifiers, and multilingual text, subject to the tokenizer's normalization and data-handling choices.
- A single consistent token ID space keeps model input and output processing straightforward.

## Consequences and open questions

- The tokenizer vocabulary and merge rules must be learned or selected using a documented, appropriately licensed corpus.
- Decide whether to use byte-level BPE or another BPE implementation after considering language coverage, normalization, whitespace handling, code, and special tokens.
- Determine vocabulary size and training configuration only after data and compute requirements are better understood.
- Add tests for common text, rare words, code identifiers, whitespace, punctuation, and multilingual or unusual Unicode input.
- This decision does not mean the tokenizer has been implemented or trained.

## Related decisions

- ADR 0002: PyTorch is the primary machine-learning framework for initial development.
- ADR 0003: A decoder-only Transformer is the proposed initial generative core.
