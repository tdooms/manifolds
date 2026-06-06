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

import torch
from torch import nn

from bae.base import Autoencoder


def tile_recon_sq(g: torch.Tensor, left: torch.Tensor, right: torch.Tensor,
                  tile_pairs: list[tuple[int, int]]) -> torch.Tensor:
    """Per-token ``hᵀKh`` recon-squared norm under the **symmetric-quotient** Gram
    ``K⁺_{ij} = ½[(L_i L_jᵀ)·(R_i R_jᵀ) + (L_i R_jᵀ)·(R_i L_jᵀ)]``.

    The bilinear encoder ``f_j = (l_j·x)(r_j·x) = xᵀ B_j x`` is symmetric in ``x``,
    so only the symmetric part of each atom ``B_j = sym(l_j ⊗ r_j)`` is observable.
    Training against the storage Gram ``(L L)·(R R)`` would penalise antisymmetric
    energy the encoder cannot produce; the symmetric quotient above is the correct
    loss target. Tile-pair by tile-pair so the full ``d_hidden × d_hidden`` Gram
    never materialises; off-diagonal pairs carry factor 2 (Hermitian symmetry),
    diagonals carry factor 1.

    The symmetric Gram ``K⁺`` for each pair is assembled once from its four
    ``hidden × hidden`` factor products, then contracted against ``g`` with a single
    ``(g_i K⁺) · g_j`` quadratic form — one ``n × h × h`` contraction per pair, not
    the two an un-merged storage + transpose pair of einsums would cost.

    ``g``: ``(..., tiles, hidden_per_tile)`` — Primitive: the latent split by tiles;
    Composite: the latent projected through ``C`` first.
    ``left`` / ``right``: ``(tiles, hidden_per_tile, d_model)`` weight slices.
    ``tile_pairs``: ``[(i, j) for i ≤ j]`` from ``combinations_with_replacement``."""
    recon_sq = 0
    for i, j in tile_pairs:
        factor = 1 if i == j else 2
        gram = 0.5 * (
            (left[i] @ left[j].mT) * (right[i] @ right[j].mT)
            + (left[i] @ right[j].mT) * (right[i] @ left[j].mT)
        )
        recon_sq = recon_sq + factor * ((g[..., i, :] @ gram) * g[..., j, :]).sum(-1)
    return recon_sq


class Primitive(Autoencoder, kind="atomic"):
    """Atomic bilinear AE — the bilinear product ``f = (Lx) ⊙ (Rx)`` *is* the latent;
    no composition matrix."""

    def __init__(self, config) -> None:
        super().__init__(config)
        self.tile_pairs = list(combinations_with_replacement(range(config.tiles), 2))
        self.left = nn.Linear(config.d_model, config.d_latent, bias=False)
        self.right = nn.Linear(config.d_model, config.d_latent, bias=False)
        torch.nn.init.orthogonal_(self.left.weight.data)
        torch.nn.init.orthogonal_(self.right.weight.data)

    def encode(self, x):
        return self.left(x) * self.right(x)

    def reconstruction(self, latent, x):
        """``(recon_sq, cross, target)`` for ``‖recon - xxᵀ‖² / ‖xxᵀ‖²``. Self-dual ⇒
        ``cross = ⟨recon, xxᵀ⟩ = ‖h‖²``."""
        tiles = self.config.tiles
        g = latent.view(*latent.shape[:-1], tiles, -1)
        left = self.left.weight.view(tiles, -1, self.config.d_model)
        right = self.right.weight.view(tiles, -1, self.config.d_model)
        recon_sq = tile_recon_sq(g, left, right, self.tile_pairs)
        cross = latent.square().sum(-1)
        target = x.square().sum(-1).square()                                # ‖xxᵀ‖² = ‖x‖⁴
        return recon_sq, cross, target
