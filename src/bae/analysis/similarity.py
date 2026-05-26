"""Bilinear-form similarity between autoencoders.

:func:`cross_gram` is the cross-AE Frobenius gram of bilinear forms,
``F[k, k'] = ⟨B_k^a, B_{k'}^b⟩_F``. The five-matmul polarization identity is
inlined here (the only callers are this module and the figure scripts under
``bae.figures.*`` / ``bae.cli.dashboard``); it expects both AEs to be bilinear
kinds with ``.left`` / ``.right`` (Primitive, Composite) — calling it on a
Baseline AE crashes with AttributeError, which is the right loud failure.

:func:`frobenius` and :func:`hungarian` are pure math on a precomputed ``F``
(+ self-Grams); the caller is expected to cache ``cross_gram(ae, ae)`` across
pairs to avoid recomputing N×(N-1) times.
"""
import torch
from scipy.optimize import linear_sum_assignment
from torch import Tensor

from bae import Autoencoder


@torch.no_grad()
def cross_gram(a: Autoencoder, b: Autoencoder) -> Tensor:
    """Pairwise Frobenius inner ``⟨B_k^a, B_{k'}^b⟩_F`` of the bilinear forms.
    Both AEs must expose ``.left`` and ``.right`` (Primitive or Composite); if
    either is a Composite (``.composition is not None``) its composition matrix
    is folded into the corresponding side."""
    L_a, R_a = a.left.weight, a.right.weight
    L_b, R_b = b.left.weight, b.right.weight
    # Polarization of the symmetric rank-2 form ½(lrᵀ+rlᵀ) — four pairwise Grams, Hadamard-combined.
    M = 0.5 * ((L_a @ L_b.T) * (R_a @ R_b.T) + (L_a @ R_b.T) * (R_a @ L_b.T))
    if a.composition is not None:
        M = a.composition.weight @ M
    if b.composition is not None:
        M = M @ b.composition.weight.T
    return M


@torch.no_grad()
def frobenius(F: Tensor, fa_norm: Tensor, fb_norm: Tensor) -> Tensor:
    """``√cos(T_a, T_b) = ‖F‖_F / √(‖F_aa‖_F · ‖F_bb‖_F)`` with
    ``T = Σ_k B_k ⊗ B_k`` the product-space recon tensor; one matrix norm
    collapses ``⟨T_a, T_b⟩ = ‖F‖²_F``."""
    return F.norm() / (fa_norm * fb_norm).sqrt()


def off_diagonal_mean(block: Tensor) -> float:
    """Average of off-diagonal entries of a square matrix. Used by the similarity
    heatmaps to report a single-number summary per panel."""
    n = block.shape[0]
    return float(block.sum() - block.trace()) / (n * n - n)


@torch.no_grad()
def hungarian(F: Tensor, fa_diag: Tensor, fb_diag: Tensor, *, topk: int = 1024) -> Tensor:
    """Matched-trace similarity on the top-``topk`` composites (by ``‖B_k‖²_F``).
    ``linear_sum_assignment`` finds π* maximising the matched inner sum;
    normalised as ``2·Σ_k F[ka_k, kb_{π(k)}] / (Σ_k ‖B_a_k‖²_F + Σ_k ‖B_b_k‖²_F)``."""
    ka = fa_diag.argsort(descending=True)[:topk]
    kb = fb_diag.argsort(descending=True)[:topk]
    sub = F[ka][:, kb]
    row, col = linear_sum_assignment(sub.float().cpu().numpy(), maximize=True)
    return 2 * sub[row, col].sum() / (fa_diag[ka].sum() + fb_diag[kb].sum())
