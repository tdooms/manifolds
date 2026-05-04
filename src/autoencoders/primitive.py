"""Primitive bilinear AE — the simplest variant: latents ``h = (Lx)·(Rx)`` with no
bottleneck. ``recon = hᵀKh`` with ``K = (LLᵀ) ⊙ (RRᵀ)`` is evaluated tile-by-tile so the
d_latent × d_latent Gram never materialises.
"""
from itertools import combinations_with_replacement

import torch
from quimb.tensor import Tensor
from torch import nn

from autoencoders.base import Autoencoder, auto_tiles, format_hoyer


class Primitive(Autoencoder, kind="identity"):
    def __init__(self, config) -> None:
        super().__init__(config)
        self.tiles = config.tiles or auto_tiles(config.d_latent)
        self.inds = list(combinations_with_replacement(range(self.tiles), 2))

        self.left = nn.Linear(config.d_model, config.d_latent, bias=False)
        self.right = nn.Linear(config.d_model, config.d_latent, bias=False)
        self.offset = nn.Parameter(torch.zeros(config.d_latent))

        torch.nn.init.orthogonal_(self.left.weight.data)
        torch.nn.init.orthogonal_(self.right.weight.data)

    @staticmethod
    def format_name(config) -> str:
        """Canonical save-folder name. Factor notation: d_latent / d_model is the
        expansion factor (Primitive has no separate hidden — the bilinear product IS the
        latent)."""
        exp = config.d_latent // config.d_model
        parts = [config.kind, f"l{config.layer:02d}", f"x{exp}",
                 format_hoyer(config.hoyer), *config.tags]
        return "-".join(parts)

    @property
    def name(self) -> str:
        return self.format_name(self.config)

    def encode(self, x):
        return self.left(x) * self.right(x)

    def reconstruction(self, latent, x):
        """``(recon_sq, cross, target)`` for ``‖recon - xxᵀ‖² / ‖xxᵀ‖²``. Self-dual ⇒
        ``cross = ⟨recon, xxᵀ⟩ = ‖h‖²``. ``recon_sq = hᵀKh`` evaluated tile-by-tile."""
        g = latent.view(*latent.shape[:-1], self.tiles, -1)
        left = self.left.weight.view(self.tiles, -1, self.config.d_model)
        right = self.right.weight.view(self.tiles, -1, self.config.d_model)

        sub = lambda i: (g[..., i, :], left[i], right[i])
        pattern = "...h, hl, hr, ...k, kl, kr -> ..."

        recon_sq = sum(((i != j) + 1) * torch.einsum(pattern, *sub(i), *sub(j)) for i, j in self.inds)
        cross = latent.square().sum(-1)
        target = x.square().sum(-1).square()                                # ‖xxᵀ‖² = ‖x‖⁴
        return recon_sq, cross, target

    def network(self, mod: str):
        """B_k = (l_k r_kᵀ + r_k l_kᵀ)/2 as a TN. Latent axis kept open as a hyperedge
        across both polarised legs."""
        u = torch.stack([self.left.weight + self.right.weight,
                         self.left.weight - self.right.weight], dim=0)
        return (
            Tensor(u, inds=[f"s:{mod}", f"h:{mod}", "i:0"], tags=["U"])
            & Tensor(u, inds=[f"s:{mod}", f"h:{mod}", "i:1"], tags=["U"])
            & Tensor(torch.tensor([1, -1], **self._like()) / 4.0, inds=[f"s:{mod}"], tags=["S"])
        )
