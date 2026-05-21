"""Composite bilinear AE — bilinear hidden ``f = (Lx)·(Rx)``, latents ``h = Cf``.

Reconstruction is ``recon = Σ_k h_k B_k`` with ``B_k = Σ_j C[k,j] · l_j r_jᵀ``; the squared
norm collapses to ``hᵀKh`` for the latent Gram ``K = C·((LLᵀ) ⊙ (RRᵀ))·Cᵀ``. We never
materialise ``K`` — the bilinear form is evaluated tile-by-tile on ``g = h @ C`` via
the shared :func:`bae.primitive.tile_recon_sq` primitive.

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
        """Per-entry importance of the composition matrix: ``|C[k,j]| · ‖L_j‖ · ‖R_j‖``.
        Gauge-invariant — rescaling ``(L_j, R_j) → (s·L_j, R_j/s)`` leaves the score
        unchanged. The :class:`Sparsifier` keeps the top-K entries by this score."""
        scale = self.left.weight.norm(dim=1) * self.right.weight.norm(dim=1)
        return w.abs() * scale[None, :].to(w.dtype)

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
