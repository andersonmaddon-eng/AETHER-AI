"""Smoke tests for the initial AETHER Python package scaffold."""


def test_top_level_package_imports():
    import aether

    assert aether is not None


def test_component_packages_import():
    from aether import data, model, tokenizer, training

    assert all(component is not None for component in (data, model, tokenizer, training))
