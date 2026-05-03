"""Hoyer-on-weights variant of Composite — retired. Kept registered under
``kind="sparse-weighted"`` so existing checkpoints load via ``Autoencoder.load(...)``.

Inherits Composite wholesale; the original training-time additions (``ste_prune``,
custom ``loss_fn``, ``prune`` method) are no longer maintained. State-dict layout matches
Composite (left.weight, right.weight, down.weight, offset).
"""
from autoencoders.composite import Composite


class CompositeWeighted(Composite, kind="sparse-weighted"):
    pass
