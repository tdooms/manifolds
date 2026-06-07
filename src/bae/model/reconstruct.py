"""The one contraction the whole library turns on: the Frobenius Gram of symmetric
bilinear atoms. :func:`tile_recon_sq` sums it over tile pairs as a quadratic form
(the recon-squared norm in the loss); :func:`bae.analysis.metrics.cross_gram` folds
compositions around it; ``Composite.importance`` is its diagonal.
"""
from torch import Tensor


def sym_gram(left_a: Tensor, right_a: Tensor, left_b: Tensor, right_b: Tensor) -> Tensor:
    """Frobenius Gram of symmetric rank-2 atoms ``½(l rᵀ + r lᵀ)``:

        ⟨sym(lᵢrᵢᵀ), sym(l'ⱼr'ⱼᵀ)⟩_F = ½[(LₐL_bᵀ)⊙(RₐR_bᵀ) + (LₐR_bᵀ)⊙(RₐL_bᵀ)].

    The polarisation that makes the bilinear encoder's symmetric quotient computable
    without ever forming a ``d_model × d_model`` atom: four ``a×b`` factor Grams,
    Hadamard-combined. ``left*/right*`` are ``(a, d_model)`` / ``(b, d_model)``;
    returns the ``(a, b)`` atom Gram."""
    return 0.5 * (
        (left_a @ left_b.mT) * (right_a @ right_b.mT)
        + (left_a @ right_b.mT) * (right_a @ left_b.mT)
    )


def tile_recon_sq(g: Tensor, left: Tensor, right: Tensor,
                  tile_pairs: list[tuple[int, int]]) -> Tensor:
    """Per-token ``hᵀK⁺h`` recon-squared norm: the tiled :func:`sym_gram` quadratic form.

    The encoder ``f_j = (l_j·x)(r_j·x)`` only sees the symmetric part of each atom, so
    the loss-correct Gram is ``sym_gram`` (not the storage Gram ``(LLᵀ)⊙(RRᵀ)``, which
    would penalise antisymmetric energy the encoder can't produce). Done tile-pair by
    tile-pair so the full ``d_hidden × d_hidden`` Gram never materialises; off-diagonal
    pairs carry factor 2 (Hermitian symmetry), diagonals carry factor 1.

    ``g``: ``(..., tiles, hidden_per_tile)`` — Primitive: the latent split by tiles;
    Composite: the latent projected through ``C`` first.
    ``left`` / ``right``: ``(tiles, hidden_per_tile, d_model)`` weight slices.
    ``tile_pairs``: ``[(i, j) for i ≤ j]`` from ``combinations_with_replacement``."""
    recon_sq = 0
    for i, j in tile_pairs:
        factor = 1 if i == j else 2
        gram = sym_gram(left[i], right[i], left[j], right[j])
        recon_sq = recon_sq + factor * ((g[..., i, :] @ gram) * g[..., j, :]).sum(-1)
    return recon_sq
