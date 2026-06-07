"""The bilinear autoencoder family + its reconstruction math.

* :class:`Autoencoder` — registry-aware base; subclasses register via ``kind="..."``.
* :class:`Composite` / :class:`Quadratic` — composition matrix ``C``; sparsifier on / off.
* :class:`Primitive` — bilinear product *is* the latent, no ``C``.
* :class:`Baseline` — linear top-k SAE baseline (vector reconstruction).
* :class:`Config` — pure data hyperparameter bag.
* :func:`sym_gram` / :func:`tile_recon_sq` — the symmetric-atom Gram and its tiled
  quadratic form, the shared bilinear math (see :mod:`bae.model.reconstruct`).

Importing this package registers every ``kind`` in ``Autoencoder._subclasses``.
"""
from bae.model.base import Autoencoder, Config
from bae.model.baseline import Baseline
from bae.model.composite import Composite, Quadratic
from bae.model.primitive import Primitive
from bae.model.reconstruct import sym_gram, tile_recon_sq

__all__ = ["Autoencoder", "Baseline", "Composite", "Config", "Primitive", "Quadratic",
           "sym_gram", "tile_recon_sq"]
