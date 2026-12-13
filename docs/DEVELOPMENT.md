# AETHER AI — Development Guide

This guide describes how to contribute while the project is still being established. Tooling and implementation conventions will be updated when the technical stack is selected.

## 1. Before making a change

1. Read the [README](../README.md) and [roadmap](ROADMAP.md).
2. Check existing issues and pull requests to avoid duplicating work.
3. For larger changes, open an issue to discuss the goal and approach first.
4. Keep changes focused and explain their purpose.

## 2. Branches and commits

- Use a short, descriptive branch name, such as `docs/update-roadmap` or `feat/data-loader`.
- Prefer one logical change per pull request.
- Write commit messages that describe the change, for example: `docs: clarify project setup`.
- Do not commit secrets, credentials, private datasets, or generated artifacts that do not belong in source control.

## 3. Code quality

The implementation language and toolchain have not yet been selected. Until they are:

- Prefer readable, maintainable code over clever shortcuts.
- Keep modules focused and interfaces explicit.
- Add tests with new behavior once a test framework is selected.
- Document non-obvious decisions and configuration.
- Avoid introducing dependencies without explaining why they are needed.
- Do not add placeholder code that appears functional but is not.

Language-specific formatting, linting, type-checking, and test commands will be documented after the stack is chosen.

## 4. Data and model artifacts

Before adding data or model artifacts:

- Verify that the source and license permit the intended use.
- Record provenance and any relevant restrictions.
- Do not commit personal, confidential, or sensitive data.
- Avoid checking large datasets, checkpoints, or generated binaries into Git without an explicit storage plan.
- Document how artifacts can be obtained or reproduced when redistribution is not permitted.

## 5. Safety, privacy, and security

- Treat safety and privacy as design requirements, not last-minute additions.
- Do not include real secrets in code, examples, logs, or issues.
- Report suspected vulnerabilities privately through an appropriate maintainer-approved channel rather than posting exploit details publicly.
- Describe limitations and known failure modes honestly.

## 6. Pull request checklist

Before requesting review, confirm that:

- [ ] The change has a clear purpose and appropriate scope.
- [ ] Documentation is updated where needed.
- [ ] Tests or validation have been added where applicable.
- [ ] No secrets or restricted data are included.
- [ ] Licensing and attribution requirements have been respected.
- [ ] Claims in the change description match what the code actually does.

## 7. Technical decisions

Record significant architecture and tooling decisions in documentation before they become hard to change. Include:

- Context and problem.
- Options considered.
- Decision and rationale.
- Trade-offs and risks.
- Date and status.

This guide is intentionally lightweight. It should become more specific as the repository gains a defined implementation stack.
