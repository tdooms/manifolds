"""Hoyer-on-weights variant of Composite — retired. Kept registered under
``kind="mixed-weighted"`` so existing checkpoints load via ``Autoencoder.load(...)``.

Inherits Composite wholesale; the original training-time additions (``ste_prune``,
custom ``loss_fn``, ``prune`` method) are no longer maintained. State-dict layout matches
Composite (left.weight, right.weight, down.weight, offset) — strict-load works against
``mixed-weighted-v2-...`` folders saved before the retirement.
"""
from autoencoders.composite import Composite


class CompositeWeighted(Composite, kind="mixed-weighted"):
    pass
