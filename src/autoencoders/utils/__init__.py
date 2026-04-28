"""Shared training-time utilities.

* :class:`Cache` / :class:`LiveCache` — token-flat activation sources (disk-cached vs live).
* :func:`live_source` — per-LLM-batch generator shared by ``LiveCache`` and ``extract.py``.
* :class:`CacheWriter` — appends shards to a cache directory, supports extend mode.
* :class:`Hooked` / :func:`hook_module` — extract activations from a transformer layer.
* :class:`Sparsifier` / :func:`topk_mask` — top-k mask scheduler for the ``D`` matrix.
* ``functions.*`` — :func:`density`, :func:`tiled_product`, kernel helpers.
"""
from autoencoders.utils.cache import Cache, CacheWriter, LiveCache, live_source
from autoencoders.utils.functions import *
from autoencoders.utils.hooks import Hooked, hook_module
from autoencoders.utils.sparsifier import Sparsifier, topk_mask
