"""Canonical project paths — the single source of truth for every artefact location.

Every CLI derives its in/out directories from these constants. Inline ``WEIGHTS / base / name``
at the call site rather than wrapping in a helper; the literals appear nowhere else in the source.

Layout::

    _activations/<base>-l<NN>-<target>/   manifest.json + shard_NNNN.safetensors
    _weights/<base>/<ae.config.name>/     config.json + model.safetensors
    artifacts/manifolds/<base>/<ae.config.name>/composite/{ranked,random}/composite_NNNNN.html
"""
import pathlib

WEIGHTS = pathlib.Path("_weights")
ACTIVATIONS = pathlib.Path("_activations")
MANIFOLDS = pathlib.Path("artifacts/manifolds")
