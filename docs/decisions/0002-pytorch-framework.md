# ADR 0002: Select PyTorch as the Primary ML Framework

- **Status:** Accepted for initial development
- **Date:** 2026-12-12
- **Decision owners:** AETHER project maintainers

## Context

AETHER is planned as a general-purpose language model with initial priorities in everyday assistance, reasoning, and programming. The project needs a machine-learning framework for implementing neural-network components and, when resources and the design are ready, training and experimentation.

The model architecture, tokenizer, training corpus, parameter count, and hardware target have not yet been selected. This decision does not settle those questions.

## Decision

Use **PyTorch** as AETHER's primary machine-learning framework for initial research and implementation.

Official project: https://pytorch.org/

## Rationale

- Provides flexible tensor and neural-network building blocks.
- Supports research-oriented model implementation and training workflows.
- Has a broad ecosystem of learning resources and community-developed tools.
- Leaves the project room to investigate different architectures before committing to a model design.

## Alternatives considered

- **TensorFlow:** A capable machine-learning framework with a broad deployment ecosystem. It remains a possible tool for future interoperability or deployment needs, but is not the primary framework selected here.
- **JAX:** A strong option for high-performance numerical computing and research. It is not selected as the initial primary framework to keep the first implementation path focused.

These are high-level project considerations, not a claim that one framework is universally superior.

## Consequences

- Initial model code and training prototypes should use PyTorch unless a documented technical reason justifies an exception.
- Dependencies and supported versions must be chosen when the implementation environment is defined.
- This decision does not imply that training has started or that model weights, inference services, or performance results exist.
- Revisit the choice if project requirements or hardware constraints show that another approach is materially more suitable.

## Related decisions still open

- Model architecture and attention design.
- Tokenizer and vocabulary strategy.
- Compute, storage, and hardware constraints.
- Initial model scale and training approach.
- Data sourcing, licensing, privacy, and governance.
