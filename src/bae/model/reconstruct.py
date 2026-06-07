"""Shared reconstruction math for the bilinear AE kinds (Primitive, Composite).

``tile_recon_sq`` is the per-token ``hᵀK⁺h`` recon-squared norm under the
symmetric-quotient Gram. It lives here, not on either kind, because both
:class:`bae.model.primitive.Primitive` and :class:`bae.model.composite.Composite`
contract through it.
"""
from torch import Tensor


def tile_recon_sq(g: Tensor, left: Tensor, right: Tensor,
                  tile_pairs: list[tuple[int, int]]) -> Tensor:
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
