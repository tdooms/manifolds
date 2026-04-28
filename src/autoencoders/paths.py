"""Canonical project paths — anchored to the repo root so every CLI works the same regardless
of where ``uv run`` is invoked from. Inline ``WEIGHTS / base / name`` at the call site; the
literals appear nowhere else in the source.

Layout::

    _activations/<base>-l<NN>-<target>/   manifest.json + shard_NNNN.safetensors + sequences.safetensors
    _weights/<base>/<ae.config.name>/     config.json + model.safetensors
    artifacts/manifolds/<base>/<ae.config.name>/   index.json + composite_NNNNN.{feather,json}
"""
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]                          # src/autoencoders/paths.py → repo root
WEIGHTS = ROOT / "_weights"
ACTIVATIONS = ROOT / "_activations"
MANIFOLDS = ROOT / "artifacts" / "manifolds"
