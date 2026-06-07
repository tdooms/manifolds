"""Primitive bilinear AE — the simplest variant: latents ``h = (Lx)·(Rx)`` with no
bottleneck. ``recon = hᵀKh`` under the symmetric-quotient Gram ``K⁺`` is evaluated
tile-by-tile so the ``d_latent × d_latent`` Gram never materialises.

:class:`Composite` extends this class: it adds a composition matrix between the bilinear
features and the latents, overrides ``encode`` and ``reconstruction`` to thread that
matrix through. The shared :func:`tile_recon_sq` primitive at the top does the actual
``hᵀKh`` arithmetic in both kinds, in the symmetric quotient — the only subspace
the bilinear encoder can represent.
"""
from itertools import combinations_with_replacement

from torch import nn

from bae.model.base import Autoencoder
from bae.model.reconstruct import tile_recon_sq


class Primitive(Autoencoder, kind="atomic"):
    """Atomic bilinear AE — the bilinear product ``f = (Lx) ⊙ (Rx)`` *is* the latent;
    no composition matrix."""

    def __init__(self, config) -> None:
        super().__init__(config)
        self.tiles = max(1, config.d_latent // (4 * config.d_model))        # memory chunking
        self.tile_pairs = list(combinations_with_replacement(range(self.tiles), 2))
        self.left = nn.Linear(config.d_model, config.d_latent, bias=False)
        self.right = nn.Linear(config.d_model, config.d_latent, bias=False)
        nn.init.orthogonal_(self.left.weight.data)
        nn.init.orthogonal_(self.right.weight.data)

    def encode(self, x):
        return self.left(x) * self.right(x)

    def reconstruction(self, latent, x):
        """``(recon_sq, cross, target)`` for ``‖recon - xxᵀ‖² / ‖xxᵀ‖²``. Self-dual ⇒
        ``cross = ⟨recon, xxᵀ⟩ = ‖h‖²``."""
        g = latent.view(*latent.shape[:-1], self.tiles, -1)
        left = self.left.weight.view(self.tiles, -1, self.config.d_model)
        right = self.right.weight.view(self.tiles, -1, self.config.d_model)
        recon_sq = tile_recon_sq(g, left, right, self.tile_pairs)
        cross = latent.square().sum(-1)
        target = x.square().sum(-1).square()                                # ‖xxᵀ‖² = ‖x‖⁴
        return recon_sq, cross, target
