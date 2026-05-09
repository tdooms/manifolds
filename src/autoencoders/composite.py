"""Composite bilinear AE — bilinear hidden ``f = (Lx)·(Rx)``, latents ``h = Df``.

Reconstruction is ``recon = Σ_k h_k B_k`` with ``B_k = Σ_j D[k,j] · l_j r_jᵀ``; the squared
norm collapses to ``hᵀKh`` for the latent Gram ``K = D·((LLᵀ) ⊙ (RRᵀ))·Dᵀ``. We never
materialise ``K`` — the bilinear form is evaluated tile-by-tile on ``g = h @ D``.

``Quadratic`` is a Composite subclass that disables the Sparsifier (``sparsify -> []``).
Same architecture, different training mode — encoded as a subclass override.
"""
from itertools import combinations_with_replacement

import quimb.tensor
import torch
from einops import einsum
from torch import nn

from autoencoders.base import Autoencoder


class Composite(Autoencoder, kind="composite"):
    def __init__(self, config) -> None:
        super().__init__(config)
        self.tile_pairs = list(combinations_with_replacement(range(config.tiles), 2))

        self.left = nn.Linear(config.d_model, config.d_hidden, bias=False)
        self.right = nn.Linear(config.d_model, config.d_hidden, bias=False)
        self.down = nn.Linear(config.d_hidden, config.d_latent, bias=False)
        self.offset = nn.Parameter(torch.zeros(config.d_latent))

        torch.nn.init.orthogonal_(self.left.weight.data)
        torch.nn.init.orthogonal_(self.right.weight.data)
        torch.nn.init.orthogonal_(self.down.weight.data)

    @property
    def sparsify(self):
        return [(self.down, self._gauge_mask)]

    def _gauge_mask(self, w: torch.Tensor, k: int) -> torch.Tensor:
        """Top-k by gauge-invariant effective contribution: ``|D[k,j]| · ‖L_j‖ · ‖R_j‖``.
        Avoids phantom features (large D, vanishing L/R) winning the sparsifier mask."""
        scale = (self.left.weight.norm(dim=1) * self.right.weight.norm(dim=1)).to(w.dtype)
        score = (w.abs() * scale[None, :]).flatten()
        mask = torch.zeros_like(score, dtype=w.dtype)
        mask[score.topk(k).indices] = 1
        return mask.view_as(w)

    def encode(self, x):
        return self.down(self.left(x) * self.right(x))

    def reconstruction(self, latent, x):
        """``(recon_sq, cross, target)`` for ``‖recon - xxᵀ‖² / ‖xxᵀ‖²``. Self-dual ⇒
        ``cross = ⟨recon, xxᵀ⟩ = ‖h‖²``. ``recon_sq = hᵀKh`` evaluated tile-by-tile on
        ``g = h @ D`` — the d_hidden × d_hidden Gram never materialises."""
        tiles = self.config.tiles
        g = (latent @ self.down.weight).view(*latent.shape[:-1], tiles, -1)
        left = self.left.weight.view(tiles, -1, self.config.d_model)
        right = self.right.weight.view(tiles, -1, self.config.d_model)

        sub = lambda i: (g[..., i, :], left[i], right[i])
        pattern = "...h, hl, hr, ...k, kl, kr -> ..."                       # off-diagonal pairs count twice
        recon_sq = sum((1 if i == j else 2) * torch.einsum(pattern, *sub(i), *sub(j))
                       for i, j in self.tile_pairs)
        cross = latent.square().sum(-1)
        target = x.square().sum(-1).square()                                # ‖xxᵀ‖² = ‖x‖⁴
        return recon_sq, cross, target

    def forms(self, ids: torch.Tensor) -> torch.Tensor:
        """Symmetric bilinear forms ``B_k = Σⱼ D[k,j]·(lⱼrⱼᵀ + rⱼlⱼᵀ)/2`` for the requested
        composite ids. Caller chunks over ``ids`` to bound the (m, d_hidden, d_model)
        intermediate."""
        D = self.down.weight[ids]
        sym = einsum(D, self.left.weight, self.right.weight, "m h, h a, h b -> m a b")
        return 0.5 * (sym + sym.transpose(-2, -1))

    def network(self, mod: str):
        """Polarised TN: ``B_k = Σ_h D[k,h] · ¼ Σ_s s · u_s,h u_s,h^T`` with
        ``u_s = (L+R, L-R)`` and ``s ∈ {+1, -1}``. Open index ``h:{mod}``;
        contracted indices ``s:{mod}``, ``f:{mod}`` (hidden), ``i:0`` / ``i:1``
        (the two model axes)."""
        u = torch.stack([self.left.weight + self.right.weight,
                         self.left.weight - self.right.weight], dim=0)
        sign = u.new_tensor([1, -1]) / 4.0
        TN = quimb.tensor.Tensor
        return (TN(u, inds=[f"s:{mod}", f"f:{mod}", "i:0"], tags=["U"])
                & TN(u, inds=[f"s:{mod}", f"f:{mod}", "i:1"], tags=["U"])
                & TN(self.down.weight, inds=[f"h:{mod}", f"f:{mod}"], tags=["D"])
                & TN(sign, inds=[f"s:{mod}"], tags=["S"]))

    @torch.no_grad()
    def canonicalize(self):
        """Gauge fix on materialised weights: ``‖L_j‖ = ‖R_j‖ = 1``, ``⟨L_j, R_j⟩ ≥ 0``;
        absorbed scale moves into ``D``. Forward, loss, and B_k are invariant. Training-time
        gauge correction lives in ``gauge_invariant_topk`` — this is post-hoc only."""
        L, R = self.left.weight, self.right.weight
        nl = L.norm(dim=1, keepdim=True).clamp_min(1e-30)
        nr = R.norm(dim=1, keepdim=True).clamp_min(1e-30)
        sign = (L * R).sum(-1, keepdim=True).sign()
        sign[sign == 0] = 1                                                 # exactly-orthogonal feature: keep R as-is
        L.div_(nl)
        R.div_(nr).mul_(sign)
        self.down.weight.mul_((nl * nr * sign).flatten().to(self.down.weight))


class Quadratic(Composite, kind="quadratic"):
    """Composite with the Sparsifier disabled — same architecture, dense ``D``."""

    @property
    def sparsify(self):
        return []
