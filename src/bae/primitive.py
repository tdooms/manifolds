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

    ``g``: ``(..., tiles, hidden_per_tile)`` — Primitive: the latent split by tiles;
    Composite: the latent projected through ``C`` first.
    ``left`` / ``right``: ``(tiles, hidden_per_tile, d_model)`` weight slices.
    ``tile_pairs``: ``[(i, j) for i ≤ j]`` from ``combinations_with_replacement``."""
    pattern = "...h, hl, hr, ...k, kl, kr -> ..."
    recon_sq = 0
    for i, j in tile_pairs:
        factor = 1 if i == j else 2
        storage_part = torch.einsum(
            pattern, g[..., i, :], left[i], right[i], g[..., j, :], left[j], right[j])
        transpose_part = torch.einsum(
            pattern, g[..., i, :], left[i], right[i], g[..., j, :], right[j], left[j])
        recon_sq = recon_sq + factor * 0.5 * (storage_part + transpose_part)
    return recon_sq


def tile_recon_sq_sym_parts(g: torch.Tensor, left: torch.Tensor, right: torch.Tensor,
                            tile_pairs: list[tuple[int, int]]) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric-quotient and storage reconstruction norms.

    ``tile_recon_sq`` uses the storage Gram

        ``G_ij = (L_i L_jᵀ) ⊙ (R_i R_jᵀ)``.

    For targets ``xxᵀ ∈ Sym_d`` the quotient-correct Gram is instead

        ``G⁺_ij = ½[(L_i L_jᵀ) ⊙ (R_i R_jᵀ)
                    + (L_i R_jᵀ) ⊙ (R_i L_jᵀ)]``.

    Returns ``(sym_recon_sq, storage_recon_sq)`` so callers can log the removed
    antisymmetric penalty ``storage - sym`` without a second contraction.
    """
    pattern = "...h, hl, hr, ...k, kl, kr -> ..."
    sym = 0
    storage = 0
    for i, j in tile_pairs:
        factor = 1 if i == j else 2
        storage_part = torch.einsum(
            pattern, g[..., i, :], left[i], right[i], g[..., j, :], left[j], right[j])
        transpose_part = torch.einsum(
            pattern, g[..., i, :], left[i], right[i], g[..., j, :], right[j], left[j])
        storage = storage + factor * storage_part
        sym = sym + factor * 0.5 * (storage_part + transpose_part)
    return sym, storage


def tile_recon_sq_tr0_parts(g: torch.Tensor, left: torch.Tensor, right: torch.Tensor,
                            tile_pairs: list[tuple[int, int]], d_model: int) -> tuple[
                                torch.Tensor, torch.Tensor, torch.Tensor]:
    """Traceless-symmetric, symmetric, and storage reconstruction norms.

    This is the next exact quotient after symmetry for unit-normalised product
    targets: ``xx^T - I/d`` lies in the traceless symmetric subspace. For atoms
    ``A_j = l_j r_j^T`` with ``tau_j = tr(sym(A_j)) = l_j^T r_j``,

        ``<P0 sym(A_i), P0 sym(A_j)> = G_sym_ij - tau_i tau_j / d``.

    Returns ``(tr0_recon_sq, sym_recon_sq, storage_recon_sq)``. The two
    differences are the removed trace and antisymmetric energies.
    """
    pattern = "...h, hl, hr, ...k, kl, kr -> ..."
    trace_pattern = "...h, h, ...k, k -> ..."
    tr0 = 0
    sym = 0
    storage = 0
    for i, j in tile_pairs:
        factor = 1 if i == j else 2
        tau_i = (left[i] * right[i]).sum(dim=1)
        tau_j = (left[j] * right[j]).sum(dim=1)
        storage_part = torch.einsum(
            pattern, g[..., i, :], left[i], right[i], g[..., j, :], left[j], right[j])
        transpose_part = torch.einsum(
            pattern, g[..., i, :], left[i], right[i], g[..., j, :], right[j], left[j])
        trace_part = torch.einsum(trace_pattern, g[..., i, :], tau_i, g[..., j, :], tau_j) / d_model
        sym_part = 0.5 * (storage_part + transpose_part)
        storage = storage + factor * storage_part
        sym = sym + factor * sym_part
        tr0 = tr0 + factor * (sym_part - trace_part)
    return tr0, sym, storage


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
