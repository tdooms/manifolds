"""Shared training-time utilities.

* :class:`Activations` — token-flat activation source (disk shards or live model).
* :func:`write_shards` — dump any iterator of ``(acts, seq_idx, pos)`` into shuffled shards.
* :class:`Hooked` / :func:`hook_module` — extract activations from a transformer layer.
* :class:`Sparsifier` / :func:`topk_mask` — top-k mask scheduler for the ``D`` matrix.
* :func:`active_dump` — resolve the dashboard's currently-pointed-at manifold dump.
"""
import json
import pathlib

from autoencoders import MANIFOLDS
from autoencoders.utils.cache import Activations, write_shards
from autoencoders.utils.hooks import Hooked, hook_module
from autoencoders.utils.sparsifier import Sparsifier, topk_mask


def active_dump() -> pathlib.Path:
    """Resolve the active manifold dump from ``frontend/src/lib/manifest.json``.
    The frontend manifest is the single source of truth for "which AE is on stage";
    cluster CLI, record CLI, and feature figure all key off it."""
    m = json.loads(pathlib.Path("frontend/src/lib/manifest.json").read_text())
    return MANIFOLDS / m["base"] / m["name"]
