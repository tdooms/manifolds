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

from bae.model.base import Autoencoder
from bae.model.reconstruct import tile_recon_sq


class Composite(Autoencoder, kind="composite"):
    composition: nn.Linear                                   # always set (base declares it Optional for non-CP kinds)

    def __init__(self, config) -> None:
        super().__init__(config)
        # Memory-chunk granularity: pick so each tile's bilinear-pair einsum stays well below
        # peak VRAM. tile_width ≈ 4·d_model is the sweet spot at d_hidden=16k, d_model=1k → 4 tiles.
        self.tiles = max(1, config.d_hidden // (4 * config.d_model))
        self.tile_pairs = list(combinations_with_replacement(range(self.tiles), 2))
        self.left = nn.Linear(config.d_model, config.d_hidden, bias=False)
        self.right = nn.Linear(config.d_model, config.d_hidden, bias=False)
        self.composition = nn.Linear(config.d_hidden, config.d_latent, bias=False)
        # UNTF init for L, R: orthogonal columns scaled so each row is unit-norm. Atom
        # dyads l_a r_aᵀ then start at Frobenius norm 1 — dictionary at natural scale
        # from step 0. Composition stays orthogonal; its column-norm variance carries
        # the random atom-strength prior the sparsifier reads via `importance()`.
        scale = (config.d_hidden / config.d_model) ** 0.5
        for w in (self.left.weight.data, self.right.weight.data):
            nn.init.orthogonal_(w)
            w.mul_(scale).div_(w.norm(dim=1, keepdim=True).clamp_min(1e-8))
        nn.init.orthogonal_(self.composition.weight.data)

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
        bilinear-hidden ``g``, then the tile-pair sum. bf16 autocast on the matmul block
        when running on CUDA; CPU path stays in fp32. recon_sq is float upstream."""
        with torch.autocast(latent.device.type, dtype=torch.bfloat16, enabled=latent.is_cuda):
            g = (latent @ self.composition.weight).view(*latent.shape[:-1], self.tiles, -1)
            left = self.left.weight.view(self.tiles, -1, self.config.d_model)
            right = self.right.weight.view(self.tiles, -1, self.config.d_model)
            recon_sq = tile_recon_sq(g, left, right, self.tile_pairs)
        cross = latent.square().sum(-1)
        target = x.square().sum(-1).square()                                # ‖xxᵀ‖² = ‖x‖⁴
        return recon_sq.float(), cross, target

    @torch.no_grad()
    def canonicalize_(self) -> None:
        """In-place gauge fix: ``‖L_j‖ = ‖R_j‖ = 1``, ``⟨L_j, R_j⟩ ≥ 0``; the absorbed
        scale moves into ``C``. Forward, loss, and ``B_k`` are invariant. Run once before
        rendering / similarity comparisons so displayed signs and magnitudes are canonical."""
        L, R = self.left.weight, self.right.weight
        nl = L.norm(dim=1, keepdim=True).clamp_min(1e-30)
        nr = R.norm(dim=1, keepdim=True).clamp_min(1e-30)
        sign = (L * R).sum(-1, keepdim=True).sign()
        sign[sign == 0] = 1                                                 # exactly-orthogonal atom: keep R as-is
        L.div_(nl)
        R.div_(nr).mul_(sign)
        self.composition.weight.mul_((nl * nr * sign).flatten().to(self.composition.weight))


class Quadratic(Composite, kind="quadratic"):
    """Composite kept dense — same bilinear architecture and forward; no Sparsifier
    targets registered, so ``C`` stays full throughout training."""

    @property
    def sparsify(self):
        return []
