"""Smoke test: every CLI module imports cleanly.

Catches "consumer references a dropped API" before it ships — without this,
a typo in `extract.py` only surfaces when the user runs `uv run extract`.
"""
import importlib

import pytest


@pytest.mark.parametrize("name", ["cli.extract", "cli.plot", "cli.render", "cli.train"])
def test_module_imports(name):
    importlib.import_module(name)
