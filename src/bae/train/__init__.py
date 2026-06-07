"""Training machinery: the optimizer, the sparsifier, and the step loop.

* :class:`Aurora` — the paper's canonical optimizer (vendored Tilde implementation).
* :class:`Sparsifier` — top-K mask scheduler over each AE's ``sparsify`` contract.
* :func:`run` — the compiled train-step loop (in :mod:`bae.train.loop`).
"""
from bae.train.aurora import Aurora
from bae.train.loop import run
from bae.train.sparsifier import Sparsifier

__all__ = ["Aurora", "Sparsifier", "run"]
