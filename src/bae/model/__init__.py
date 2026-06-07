"""The bilinear autoencoder family + its reconstruction math.

* :class:`Autoencoder` — registry-aware base; subclasses register via ``kind="..."``.
* :class:`Composite` / :class:`Quadratic` — composition matrix ``C``; sparsifier on / off.
* :class:`Primitive` — bilinear product *is* the latent, no ``C``.
* :class:`Baseline` — linear top-k SAE baseline (vector reconstruction).
* :class:`Config` — pure data hyperparameter bag.
* :func:`tile_recon_sq` — shared symmetric-quotient recon norm (see :mod:`bae.model.reconstruct`).

Importing this package registers every ``kind`` in ``Autoencoder._subclasses``.
"""
from bae.model.base import Autoencoder, Config
from bae.model.baseline import Baseline
from bae.model.composite import Composite, Quadratic
from bae.model.primitive import Primitive
from bae.model.reconstruct import tile_recon_sq

__all__ = ["Autoencoder", "Baseline", "Composite", "Config", "Primitive", "Quadratic", "tile_recon_sq"]
