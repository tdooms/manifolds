"""Shared training-time utilities.

* :class:`Activations` — token-flat activation source (disk shards or live model).
* :func:`write_shards` — dump any iterator of ``(acts, seq_idx, pos)`` into shuffled shards.
* :class:`Hooked` / :func:`hook_module` — extract activations from a transformer layer.
* :class:`Sparsifier` / :func:`topk_mask` — top-k mask scheduler for the ``D`` matrix.

For "the active dashboard atlas", import :func:`analysis.atlas.active`.
"""
from autoencoders.utils.cache import Activations, write_shards
from autoencoders.utils.hooks import Hooked, hook_module
from autoencoders.utils.sparsifier import Sparsifier, topk_mask
