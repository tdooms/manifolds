"""Smoke test every registered CLI: import + run with ``--help`` to catch
arg-parse / signature regressions before the user does.

The list mirrors ``[project.scripts]`` in ``pyproject.toml``.
"""
import importlib
import subprocess
import sys

import pytest

CLIS = ("train", "extract", "figure", "dashboard", "cluster", "collapse", "record", "evaluate")


@pytest.mark.parametrize("name", CLIS)
def test_module_imports(name):
    importlib.import_module(f"bae.cli.{name}")


@pytest.mark.parametrize("name", ("figure", "dashboard"))
def test_help_runs(name):
    """argparse-based CLIs respond to ``--help`` without touching weights or GPU.
    Hydra-based ones (train, extract) are excluded — Hydra's ``--help`` prints the
    resolved config which loads model deps."""
    r = subprocess.run([sys.executable, "-m", f"bae.cli.{name}", "--help"],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, f"{name} --help failed: {r.stderr}"
