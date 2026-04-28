"""Ordered bilinear AE: cumulative-prefix loss over the d_features latents collapses (via the
masked-kernel trick) to ``fᵀ((LLᵀ) ⊙ (RRᵀ) ⊙ G)f`` with ``G[i,j] = (d−max(i,j))/d``. Early
features carry more reconstruction weight, so an importance ordering emerges. Density is
``htail``-weighted in the regulariser to match.
"""
from itertools import combinations_with_replacement

import torch
from torch import nn

from autoencoders.base import Autoencoder, Config
from autoencoders.utils import density, tiled_masked_product


class Ordered(Autoencoder, kind="ordered", version=2):
    def __init__(self, config) -> None:
        super().__init__(config)
        self.tiles = config.tiles
        self.inds = list(combinations_with_replacement(range(config.tiles), 2))

        ints = torch.arange(1, config.d_features + 1, dtype=torch.float).flip(0)
        self.counts = nn.Buffer(ints / config.d_features, persistent=False)
        self.htail = nn.Buffer(ints.reciprocal().cumsum(0).flip(0), persistent=False)

        self.left = nn.Linear(config.d_model, config.d_features, bias=False)
        self.right = nn.Linear(config.d_model, config.d_features, bias=False)

        torch.nn.init.orthogonal_(self.left.weight.data)
        torch.nn.init.orthogonal_(self.right.weight.data)

    @staticmethod
    def from_config(**kwargs):
        return Ordered(Config(kind="ordered", version=2, **kwargs))

    def network(self, mod="inp"):
        from quimb.tensor import Tensor
        u = torch.stack([self.left.weight + self.right.weight, self.left.weight - self.right.weight], dim=0)
        return (
            Tensor(u, inds=[f"s:{mod}", f"f:{mod}", "i:0"], tags=["U"])
            & Tensor(u, inds=[f"s:{mod}", f"f:{mod}", "i:1"], tags=["U"])
            & Tensor(torch.tensor([1, -1], **self._like()) / 4.0, inds=[f"s:{mod}"], tags=["S"])
        )

    def forward(self, x):
        assert x.dim() == 2, "Ordered expects flat (n, d_model)"
        return self.left(x) * self.right(x)

    @torch.compile(fullgraph=True)
    def loss_fn(self, x, scale):
        assert x.dim() == 2, "Ordered.loss_fn expects flat (n, d_model)"
        f = self.left(x) * self.right(x)
        recon_sq = tiled_masked_product(f, self.left.weight, self.right.weight, self.tiles, self.inds)
        cross = (f.square() * self.counts).sum(-1)
        target = x.square().sum(-1).square()
        error = ((recon_sq - 2 * cross + target) / target.clamp_min(1e-6)).mean()

        dens = density(f, dim=0)
        return error + scale * self.config.hoyer * (dens * self.htail).mean(), \
               {"train/mse": error, "train/hoyer": dens.mean()}
