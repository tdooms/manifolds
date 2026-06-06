"""Composite bilinear AE — bilinear hidden ``f = (Lx)·(Rx)``, latents ``h = Cf``.

Reconstruction is ``recon = Σ_k h_k B_k`` with ``B_k = Σ_j C[k,j] · sym(l_j r_jᵀ)``;
the squared norm collapses to ``hᵀK⁺h`` for the symmetric-quotient latent Gram
``K⁺ = C·(½[(LLᵀ)·(RRᵀ) + (LRᵀ)·(RLᵀ)])·Cᵀ``. We never materialise ``K⁺`` — the
bilinear form is evaluated tile-by-tile on ``g = h @ C`` via the shared
:func:`bae.primitive.tile_recon_sq` primitive.

Sibling of :class:`Primitive` (not a subclass — they need different ``L`` / ``R`` widths,
and the only honest way to share is to repeat 4 lines of obvious init). The shared
math is :func:`tile_recon_sq`; the shared structure is the cross + target arithmetic.

``Quadratic`` is a Composite subclass with ``sparsify -> []`` — same architecture, dense
``C`` kept throughout training.
"""
from itertools import combinations_with_replacement

import torch
from torch import Tensor, nn

from bae.base import Autoencoder
from bae.primitive import tile_recon_sq


@torch.no_grad()
def unit_norm_tight_frame_(W: Tensor, eps: float = 1e-8) -> None:
    """In-place UNTF init for a tall (R ≥ d) factor. After:

        Wᵀ W ≈ (R/d) · I_d        (column-Gram, approximate)
        ‖W_a‖ = 1                  (every row unit-norm, exact)

    Closed-form, no data, ~ms-scale cost. The CP atoms `l_a r_aᵀ` start at
    Frobenius norm 1, so the represented dictionary is at the natural scale
    immediately; the optimizer doesn't spend early steps growing atoms. The
    Wᵀ W ≈ (R/d)·I is approximate because the final row-normalization slightly
    perturbs the column Gram set by `orthogonal_`, but the deviation is small
    at typical shapes (R ≫ d) and the row-norm constraint is what the
    downstream pullback metric most cares about.
    """
    R, d = W.shape
    nn.init.orthogonal_(W)                                                       # Wᵀ W = I_d (columns orthonormal)
    W.mul_((R / d) ** 0.5)                                                       # ‖rows‖² ≈ 1 on average
    W.div_(W.norm(dim=1, keepdim=True).clamp_min(eps))                           # ‖rows‖ = 1 exactly


@torch.no_grad()
def balance_cp_gauge_(left: Tensor, right: Tensor, composition: Tensor,
                      eps: float = 1e-8) -> dict[str, float]:
    """One-shot minimum-norm gauge for CP storage.

    The Composite representation is invariant under per-atom rescaling

        L_a -> p_a L_a,  R_a -> q_a R_a,  C_:a -> C_:a / (p_a q_a).

    For fixed represented bilinear forms, minimising the storage norm
    ``||L_a||² + ||R_a||² + ||C_:a||²`` sets the three norms equal to their
    geometric mean. This is only an initialization coordinate choice: it does
    not constrain training and preserves gauge-invariant sparsifier scores.
    """
    l_norm = left.float().norm(dim=1).clamp_min(eps)
    r_norm = right.float().norm(dim=1).clamp_min(eps)
    c_norm = composition.float().norm(dim=0).clamp_min(eps)
    target = (l_norm * r_norm * c_norm).pow(1.0 / 3.0)

    l_scale = target / l_norm
    r_scale = target / r_norm
    c_scale = target / c_norm

    left.mul_(l_scale[:, None].to(dtype=left.dtype, device=left.device))
    right.mul_(r_scale[:, None].to(dtype=right.dtype, device=right.device))
    composition.mul_(c_scale[None, :].to(dtype=composition.dtype, device=composition.device))

    return {
        "cp_gauge_target_norm_mean": target.mean().item(),
        "cp_gauge_l_scale_mean": l_scale.mean().item(),
        "cp_gauge_r_scale_mean": r_scale.mean().item(),
        "cp_gauge_c_scale_mean": c_scale.mean().item(),
        "cp_gauge_l_scale_min": l_scale.min().item(),
        "cp_gauge_l_scale_max": l_scale.max().item(),
        "cp_gauge_c_scale_min": c_scale.min().item(),
        "cp_gauge_c_scale_max": c_scale.max().item(),
    }


class Composite(Autoencoder, kind="composite"):
    def __init__(self, config) -> None:
        super().__init__(config)
        self.tile_pairs = list(combinations_with_replacement(range(config.tiles), 2))
        self.left = nn.Linear(config.d_model, config.d_hidden, bias=False)
        self.right = nn.Linear(config.d_model, config.d_hidden, bias=False)
        self.composition = nn.Linear(config.d_hidden, config.d_latent, bias=False)
        # UNTF init for L, R: unit-norm rows ⇒ CP atom dyads start at Frobenius
        # norm 1, not (d_m/R) ≈ 0.06. Composition stays orthogonal — its row
        # norms carry meaningful atom strength and shouldn't be normalized.
        unit_norm_tight_frame_(self.left.weight.data)
        unit_norm_tight_frame_(self.right.weight.data)
        torch.nn.init.orthogonal_(self.composition.weight.data)

    @property
    def sparsify(self):
        return [(self.composition, self.importance)]

    def importance(self, w: Tensor) -> Tensor:
        """Per-entry importance of the composition matrix:
        ``|C[k,j]| · ‖sym(l_j r_jᵀ)‖_F`` — the exact one-coefficient perturbation
        norm of latent ``k``'s represented symmetric form. Gauge-invariant under
        ``(l_j, r_j) → (s · l_j, r_j/s)``."""
        left = self.left.weight.float()
        right = self.right.weight.float()
        l2 = left.square().sum(dim=1)
        r2 = right.square().sum(dim=1)
        dot = (left * right).sum(dim=1)
        atom_norm = (0.5 * (l2 * r2 + dot.square())).clamp_min(1e-12).sqrt()
        return w.abs() * atom_norm[None, :].to(dtype=w.dtype, device=w.device)

    def encode(self, x):
        return self.composition(self.left(x) * self.right(x))

    def reconstruction(self, latent, x):
        """``(recon_sq, cross, target)``. Projects ``latent`` through ``Cᵀ`` to get the
        bilinear-hidden ``g``, then the tile-pair sum. bf16 autocast on the matmul block;
        recon_sq returned in fp32 for the loss arithmetic upstream."""
        tiles = self.config.tiles
        with torch.autocast("cuda", dtype=torch.bfloat16):
            g = (latent @ self.composition.weight).view(*latent.shape[:-1], tiles, -1)
            L = self.left.weight.view(tiles, -1, self.config.d_model)
            R = self.right.weight.view(tiles, -1, self.config.d_model)
            recon_sq = tile_recon_sq(g, L, R, self.tile_pairs)
        cross = latent.square().sum(-1)
        target = x.square().sum(-1).square()                                # ‖xxᵀ‖² = ‖x‖⁴
        return recon_sq.float(), cross, target


class Quadratic(Composite, kind="quadratic"):
    """Composite kept dense — same bilinear architecture and forward; no Sparsifier
    targets registered, so ``C`` stays full throughout training."""

    @property
    def sparsify(self):
        return []
