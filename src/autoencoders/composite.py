"""Composite bilinear AE — bilinear hidden ``f = (Lx)·(Rx)``, latents ``h = Df``.

Reconstruction is ``recon = Σ_k h_k B_k`` with ``B_k = Σ_j D[k,j] · l_j r_jᵀ``; the squared
norm collapses to ``hᵀKh`` for the latent Gram ``K = D·((LLᵀ) ⊙ (RRᵀ))·Dᵀ``. We never
materialise ``K`` — the bilinear form is evaluated tile-by-tile on ``g = h @ D``.

``D`` is sparsified externally by ``Sparsifier``. Registered under both ``"sparse"``
(Sparsifier on) and ``"dense"`` (Sparsifier off) so the save-folder name carries the
training-mode tag — same architecture, only the Sparsifier's behaviour differs.
"""
from itertools import combinations_with_replacement

import torch
from quimb.tensor import Tensor
from torch import nn
from torch.nn.utils.parametrize import is_parametrized

from autoencoders.base import Autoencoder, auto_tiles, format_hoyer


class Composite(Autoencoder, kind="sparse", aliases=("dense",)):
    def __init__(self, config) -> None:
        super().__init__(config)
        self.tiles = config.tiles or auto_tiles(config.d_hidden)
        self.inds = list(combinations_with_replacement(range(self.tiles), 2))

        self.left = nn.Linear(config.d_model, config.d_hidden, bias=False)
        self.right = nn.Linear(config.d_model, config.d_hidden, bias=False)
        self.down = nn.Linear(config.d_hidden, config.d_latent, bias=False)
        self.offset = nn.Parameter(torch.zeros(config.d_latent))

        torch.nn.init.orthogonal_(self.left.weight.data)
        torch.nn.init.orthogonal_(self.right.weight.data)
        torch.nn.init.orthogonal_(self.down.weight.data)

    @staticmethod
    def format_name(config) -> str:
        """Canonical save-folder name. Factor notation: d_hidden/d_model is ``x{exp}``;
        the ``-b{bot}-`` segment (d_latent/d_model) is omitted for ``dense`` to match the
        pre-refactor convention — dense's bottleneck was implicit in the architecture."""
        exp = config.d_hidden // config.d_model
        bot = config.d_latent // config.d_model
        size = (f"x{exp}",) if config.kind == "dense" else (f"x{exp}", f"b{bot}")
        parts = [config.kind, f"l{config.layer:02d}", *size,
                 format_hoyer(config.hoyer), *config.tags]
        return "-".join(parts)

    @property
    def name(self) -> str:
        return self.format_name(self.config)

    @property
    def sparsify(self):
        return [self.down]

    def encode(self, x):
        return self.down(self.left(x) * self.right(x))

    def reconstruction(self, latent, x):
        """``(recon_sq, cross, target)`` for ``‖recon - xxᵀ‖² / ‖xxᵀ‖²``. Self-dual ⇒
        ``cross = ⟨recon, xxᵀ⟩ = ‖h‖²``. ``recon_sq = hᵀKh`` evaluated tile-by-tile on
        ``g = h @ D`` — the d_hidden × d_hidden Gram never materialises."""
        g = (latent @ self.down.weight).view(*latent.shape[:-1], self.tiles, -1)
        left = self.left.weight.view(self.tiles, -1, self.config.d_model)
        right = self.right.weight.view(self.tiles, -1, self.config.d_model)

        sub = lambda i: (g[..., i, :], left[i], right[i])
        pattern = "...h, hl, hr, ...k, kl, kr -> ..."

        recon_sq = sum(((i != j) + 1) * torch.einsum(pattern, *sub(i), *sub(j)) for i, j in self.inds)
        cross = latent.square().sum(-1)
        target = x.square().sum(-1).square()                                # ‖xxᵀ‖² = ‖x‖⁴
        return recon_sq, cross, target

    def network(self, mod: str):
        """B_k = Σⱼ D[k,j]·(lⱼrⱼᵀ + rⱼlⱼᵀ)/2 as a TN, via polarisation."""
        u = torch.stack([self.left.weight + self.right.weight,
                         self.left.weight - self.right.weight], dim=0)
        return (
            Tensor(u, inds=[f"s:{mod}", f"f:{mod}", "i:0"], tags=["U"])
            & Tensor(u, inds=[f"s:{mod}", f"f:{mod}", "i:1"], tags=["U"])
            & Tensor(self.down.weight, inds=[f"h:{mod}", f"f:{mod}"], tags=["D"])
            & Tensor(torch.tensor([1, -1], **self._like()) / 4.0, inds=[f"s:{mod}"], tags=["S"])
        )

    @torch.no_grad()
    def canonicalize(self):
        """Gauge fix: ``‖L_j‖ = ‖R_j‖ = 1``, ``⟨L_j, R_j⟩ ≥ 0``; absorbed scale moves into ``D``.
        Forward, loss, and B_k are invariant."""
        L, R = self.left.weight, self.right.weight
        nl = L.norm(dim=1, keepdim=True).clamp_min(1e-30)
        nr = R.norm(dim=1, keepdim=True).clamp_min(1e-30)
        sign = (L * R).sum(-1, keepdim=True).sign()
        sign[sign == 0] = 1                                                 # exactly-orthogonal feature: keep R as-is

        L.div_(nl)
        R.div_(nr).mul_(sign)
        raw = self.down.parametrizations.weight.original if is_parametrized(self.down, "weight") else self.down.weight
        raw.mul_((nl * nr * sign).flatten().to(raw))
