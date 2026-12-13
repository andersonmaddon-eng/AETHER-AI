# AETHER AI

**An open-source AI project focused on learning, creating, exploring, and solving problems.**

AETHER is an early-stage effort to design and build a general-purpose AI system. The project is being developed in the open, with an emphasis on clear engineering, responsible development, accessibility, and useful documentation.

> **Project status:** Foundation and research phase. A trained model, production inference service, and released model weights do not exist yet.

## Project goals

- Build a capable general-purpose AI system through a documented, reproducible development process.
- Make the project approachable to contributors with different levels of experience.
- Treat safety, privacy, transparency, and data quality as core engineering requirements.
- Publish source code and project documentation under the repository's open-source license.
- Clearly distinguish working software from proposals and future plans.

## Current status

The repository is being organized before model implementation begins.

| Area | Status |
| --- | --- |
| Project identity and documentation | In progress |
| Research and architecture decisions | Not started |
| Data sourcing and governance | Not started |
| Model implementation | Not started |
| Training pipeline | Not started |
| Inference and deployment | Not started |
| Safety evaluation | Not started |
| Benchmarks and performance reporting | Deferred until the model is fully set up |

Roadmap items are intentions, not claims that the corresponding systems already exist. See [the roadmap](docs/ROADMAP.md) for the proposed sequence.

## Project principles

1. **Be honest about capabilities.** Do not describe planned features as implemented.
2. **Build deliberately.** Document important technical choices and their trade-offs.
3. **Respect people and data.** Use appropriately licensed data and minimize privacy risks.
4. **Design for safety.** Consider misuse, reliability, and user impact throughout development.
5. **Welcome collaboration.** Prefer clear issues, focused changes, and constructive review.

## Documentation

- [Brand specification](docs/BRAND_SPECIFICATION.md) — identity, tone, and visual direction.
- [Development guide](docs/DEVELOPMENT.md) — contribution workflow and engineering conventions.
- [Roadmap](docs/ROADMAP.md) — staged plan from research through release.

## Proposed project organization

The following is a target structure, not a claim that these directories already exist:

```text
AETHER-AI/
├── docs/
│   ├── BRAND_SPECIFICATION.md
│   ├── DEVELOPMENT.md
│   └── ROADMAP.md
├── src/                 # Model and application source code
├── configs/             # Versioned configuration files
├── tests/               # Automated tests
├── scripts/             # Reproducible development utilities
├── examples/            # Small, documented usage examples
├── README.md
└── LICENSE
```

Directories should be added when their contents are ready, rather than creating empty scaffolding prematurely.

## Getting involved

The project is in its planning and foundation stage. For now, the most useful contributions are:

- Reviewing documentation for clarity and accuracy.
- Discussing architecture options with evidence and trade-offs.
- Identifying data licensing, privacy, and safety considerations.
- Reporting documentation issues through GitHub Issues.

Please keep proposed changes focused and explain why they are useful.

## License

AETHER AI is distributed under the **GNU General Public License v3.0 (GPL-3.0)**. See [LICENSE](LICENSE) for the complete license text.

---

AETHER is being built step by step. The goal is not to claim a finished AI before it exists, but to create a solid foundation for one.
