# ADR 0003: Initial Language Model Architecture Direction

- **Status:** Accepted as the initial direction; implementation details remain open
- **Date:** 2026-12-12
- **Decision owners:** AETHER project maintainers

## Context

AETHER's initial model is intended to be a general-purpose language assistant, with early priorities in everyday assistance, reasoning, and programming. The project needs an architecture that can generate natural-language and code outputs while supporting instruction-following and conversational use.

The project has selected PyTorch as its primary machine-learning framework (see ADR 0002). Compute constraints, model scale, tokenizer, training data, and detailed architecture configuration have not yet been determined.

## Decision

Use a **decoder-only Transformer** as the proposed architecture for AETHER's initial generative language-model core.

This is an architecture direction, not a completed implementation or a claim that a trained model exists. Detailed choices—such as attention variants, positional encoding, normalization, context length, and parameter scale—remain open for later research.

## Future complementary encoder component

The project may later investigate an **encoder-only model as a separate, optional component**, documented and developed independently from the decoder-only core.

Potential uses include:
- Producing text embeddings for semantic search or similarity.
- Classifying or routing text.
- Supporting retrieval of relevant information for the generative model.

This companion is a future research direction, not part of the initial core architecture commitment. It should be added only if requirements and experiments show a clear benefit. The team should consider integration boundaries, compute and memory costs, data governance, and maintenance complexity.

An encoder-only component does not automatically improve the core model's reasoning or general intelligence. Its value depends on the task, quality of its representations, and how its outputs are integrated into the overall system.

## Rationale

- Decoder-only Transformers are a well-established approach for autoregressive text generation.
- A single generative core provides a focused starting point for conversation, writing, and code generation.
- Keeping a possible encoder companion separate allows AETHER to add specialized text-understanding or retrieval capabilities without complicating the first implementation.
- Deferring detailed design choices allows the architecture to be matched to actual requirements and available compute.

## Consequences

- Initial architecture research and prototypes should focus on a decoder-only Transformer implemented with PyTorch.
- The encoder-only companion must remain a separate future proposal with its own requirements and decision record before implementation.
- Do not assume that both components must be trained from scratch; future research should compare suitable approaches while respecting licenses and project goals.
- Formal benchmarks remain deferred until the model is fully set up, as specified in the roadmap.

## Open questions

- What compute and memory resources are realistically available?
- What initial model scale is feasible?
- Which tokenizer and text-processing strategy should be used?
- Which Transformer details are appropriate for the target scale?
- Will a separate encoder provide enough value to justify its operational complexity?
