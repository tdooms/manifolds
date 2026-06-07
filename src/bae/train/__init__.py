"""Training machinery: the optimizer and the sparsifier.

* :class:`Aurora` — the paper's canonical optimizer (vendored Tilde implementation).
* :class:`Sparsifier` — top-K mask scheduler over each AE's ``sparsify`` contract.

The training loop is :meth:`bae.model.base.Autoencoder.fit`.
"""
from bae.train.aurora import Aurora
from bae.train.auroralr import AuroraLR
from bae.train.sparsifier import Sparsifier

__all__ = ["Aurora", "AuroraLR", "Sparsifier"]
