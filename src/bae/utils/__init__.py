"""Library-public training utilities.

* :class:`Activations` — disk-cache reader yielding token-flat ``(acts, seq_idx, pos)``.
* :class:`Sparsifier` — top-K mask scheduler; reads each AE's ``sparsify`` contract
  (``[(linear, importance_fn), ...]``) to know what to mask and how to score importance.
* :class:`Aurora` — the paper's canonical optimizer (vendored Tilde implementation).

Extract-script internals — :class:`Hooked` (forward-hook wrapper), :func:`write_shards`
(shuffled-shard writer), :func:`topk_mask` (binary top-K primitive) — live in this
package but aren't re-exported here. They're for someone writing a new ``extract``
script, not for a library user with their own ``(N, d)`` tensor.
"""
from bae.utils.aurora import Aurora
from bae.utils.cache import Activations, write_shards
from bae.utils.hooks import Hooked
from bae.utils.sparsifier import Sparsifier, topk_mask

__all__ = ["Activations", "Aurora", "Sparsifier"]
