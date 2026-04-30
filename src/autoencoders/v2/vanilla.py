"""Vanilla bilinear AE: features ``f = (Lx)·(Rx)``, no bottleneck. Reconstruction is the
rank-1 sum ``Σⱼ fⱼ (lⱼ ⊗ rⱼ)``. Hoyer regulariser on per-feature firing density.
"""
from itertools import combinations_with_replacement

import torch
from torch import nn

from autoencoders.base import Autoencoder, Config
from autoencoders.utils import density, tiled_product


class Vanilla(Autoencoder, kind="vanilla", version=2):
    def __init__(self, config) -> None:
        super().__init__(config)
        self.tiles = config.tiles
        self.inds = list(combinations_with_replacement(range(config.tiles), 2))
        self.left = nn.Linear(config.d_model, config.d_features, bias=False)
        self.right = nn.Linear(config.d_model, config.d_features, bias=False)

        torch.nn.init.orthogonal_(self.left.weight.data)
        torch.nn.init.orthogonal_(self.right.weight.data)

    @staticmethod
    def from_config(**kwargs):
        return Vanilla(Config(kind="vanilla", version=2, **kwargs))

    def network(self, mod="inp"):
        """B_k = (l_k r_kᵀ + r_k l_kᵀ)/2 as a TN. Composite axis = feature axis (`h:{mod}`)
        kept open as a hyperedge across both polarised legs."""
        from quimb.tensor import Tensor
        u = torch.stack([self.left.weight + self.right.weight, self.left.weight - self.right.weight], dim=0)
        return (
            Tensor(u, inds=[f"s:{mod}", f"h:{mod}", "i:0"], tags=["U"])
            & Tensor(u, inds=[f"s:{mod}", f"h:{mod}", "i:1"], tags=["U"])
            & Tensor(torch.tensor([1, -1], **self._like()) / 4.0, inds=[f"s:{mod}"], tags=["S"])
        )

    def forward(self, x):
        assert x.dim() == 2, "Vanilla expects flat (n, d_model)"
        return self.left(x) * self.right(x)

    @torch.compile(fullgraph=True)
    def loss_fn(self, x, scale):
        assert x.dim() == 2, "Vanilla.loss_fn expects flat (n, d_model)"
        f = self.left(x) * self.right(x)
        recon_sq = tiled_product(f, self.left.weight, self.right.weight, self.tiles, self.inds)
        cross = f.square().sum(-1)
        target = x.square().sum(-1).square()
        error = ((recon_sq - 2 * cross + target) / target.clamp_min(1e-6)).mean()

        dens = density(f, dim=0).mean()
        return error + scale * self.config.hoyer * dens, {"train/mse": error, "train/hoyer": dens}
