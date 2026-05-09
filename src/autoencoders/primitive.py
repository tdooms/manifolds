"""Primitive bilinear AE — the simplest variant: latents ``h = (Lx)·(Rx)`` with no
bottleneck. ``recon = hᵀKh`` with ``K = (LLᵀ) ⊙ (RRᵀ)`` is evaluated tile-by-tile so the
d_latent × d_latent Gram never materialises.
"""
from itertools import combinations_with_replacement

import quimb.tensor
import torch
from torch import nn

from autoencoders.base import Autoencoder


class Primitive(Autoencoder, kind="atomic"):
    """Atomic bilinear AE — the bilinear product ``f = (Lx) ⊙ (Rx)`` *is* the latent;
    no ``D`` projection. Reconstruction ``recon = Σ_j f_j (l_j ⊗ r_j)`` evaluated
    tile-by-tile so the ``d_latent × d_latent`` Gram never materialises."""

    def __init__(self, config) -> None:
        super().__init__(config)
        self.tile_pairs = list(combinations_with_replacement(range(config.tiles), 2))

        self.left = nn.Linear(config.d_model, config.d_latent, bias=False)
        self.right = nn.Linear(config.d_model, config.d_latent, bias=False)
        self.offset = nn.Parameter(torch.zeros(config.d_latent))

        torch.nn.init.orthogonal_(self.left.weight.data)
        torch.nn.init.orthogonal_(self.right.weight.data)

    def encode(self, x):
        return self.left(x) * self.right(x)

    def reconstruction(self, latent, x):
        """``(recon_sq, cross, target)`` for ``‖recon - xxᵀ‖² / ‖xxᵀ‖²``. Self-dual ⇒
        ``cross = ⟨recon, xxᵀ⟩ = ‖h‖²``. ``recon_sq = hᵀKh`` evaluated tile-by-tile."""
        tiles = self.config.tiles
        g = latent.view(*latent.shape[:-1], tiles, -1)
        left = self.left.weight.view(tiles, -1, self.config.d_model)
        right = self.right.weight.view(tiles, -1, self.config.d_model)

        sub = lambda i: (g[..., i, :], left[i], right[i])
        pattern = "...h, hl, hr, ...k, kl, kr -> ..."                       # off-diagonal pairs count twice
        recon_sq = sum((1 if i == j else 2) * torch.einsum(pattern, *sub(i), *sub(j))
                       for i, j in self.tile_pairs)
        cross = latent.square().sum(-1)
        target = x.square().sum(-1).square()                                # ‖xxᵀ‖² = ‖x‖⁴
        return recon_sq, cross, target

    def network(self, mod: str):
        """Polarised TN: ``B_k = ¼ Σ_s s · u_s,k u_s,k^T`` with ``u_s = (L+R, L-R)``.
        Same structure as :meth:`Composite.network` but the latent axis ``h:{mod}``
        IS the inner axis of u (no ``D`` projection)."""
        u = torch.stack([self.left.weight + self.right.weight,
                         self.left.weight - self.right.weight], dim=0)
        sign = u.new_tensor([1, -1]) / 4.0
        TN = quimb.tensor.Tensor
        return (TN(u, inds=[f"s:{mod}", f"h:{mod}", "i:0"], tags=["U"])
                & TN(u, inds=[f"s:{mod}", f"h:{mod}", "i:1"], tags=["U"])
                & TN(sign, inds=[f"s:{mod}"], tags=["S"]))

