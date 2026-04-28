"""Mixed bilinear AE: features ``f = (Lx)·(Rx)``, composites ``h = Df``, reconstruction is the
rank-1 sum ``Σⱼ gⱼ (lⱼ ⊗ rⱼ)`` with ``g = Dᵀh``. ``D`` is sparsified externally by ``Sparsifier``.
The Hoyer regulariser uses a per-composite learnable offset (translation invariance) and
``mean(d^p)`` aggregation so dense composites are penalised harder.
"""
from itertools import combinations_with_replacement

import torch
from torch import nn

from autoencoders.base import Autoencoder, Config
from autoencoders.utils import density, tiled_product

HOYER_POWER = 2                                                             # mean(d^p): p>1 sharpens dense penalty


class Mixed(Autoencoder, kind="mixed", version=2):
    def __init__(self, config) -> None:
        super().__init__(config)
        self.tiles = config.tiles
        self.inds = list(combinations_with_replacement(range(config.tiles), 2))
        self.left = nn.Linear(config.d_model, config.d_features, bias=False)
        self.right = nn.Linear(config.d_model, config.d_features, bias=False)
        self.down = nn.Linear(config.d_features, config.d_composites, bias=False)
        self.offset = nn.Parameter(torch.zeros(config.d_composites))

        torch.nn.init.orthogonal_(self.left.weight.data)
        torch.nn.init.orthogonal_(self.right.weight.data)
        torch.nn.init.orthogonal_(self.down.weight.data)

    @staticmethod
    def from_config(**kwargs):
        return Mixed(Config(kind="mixed", version=2, **kwargs))

    @property
    def sparsify(self):
        return [self.down]

    def network(self, mod="inp"):
        """B_k = Σⱼ D[k,j]·(lⱼrⱼᵀ + rⱼlⱼᵀ)/2 as a TN, via polarisation."""
        from quimb.tensor import Tensor
        u = torch.stack([self.left.weight + self.right.weight, self.left.weight - self.right.weight], dim=0)
        return (
            Tensor(u, inds=[f"s:{mod}", f"f:{mod}", "i:0"], tags=["U"])
            & Tensor(u, inds=[f"s:{mod}", f"f:{mod}", "i:1"], tags=["U"])
            & Tensor(self.down.weight, inds=[f"h:{mod}", f"f:{mod}"], tags=["D"])
            & Tensor(torch.tensor([1, -1], **self._like()) / 4.0, inds=[f"s:{mod}"], tags=["S"])
        )

    def forward(self, x):
        assert x.dim() == 2, "Mixed expects flat (n, d_model)"
        return self.left(x) * self.right(x)

    @torch.compile(fullgraph=True)
    def loss_fn(self, x, scale):
        assert x.dim() == 2, "Mixed.loss_fn expects flat (n, d_model)"
        f = self.left(x) * self.right(x)
        h = self.down(f)
        g = h @ self.down.weight

        recon_sq = tiled_product(g, self.left.weight, self.right.weight, self.tiles, self.inds)
        cross = h.square().sum(-1)                                          # = g·f for the rank-1 expansion
        target = x.square().sum(-1).square()                                # ‖xxᵀ‖² = ‖x‖⁴
        error = ((recon_sq - 2 * cross + target) / target.clamp_min(1e-6)).mean()

        d = density(h + self.offset, dim=0)
        return error + scale * self.config.hoyer * d.pow(HOYER_POWER).mean(), \
               {"train/mse": error, "train/hoyer": d.mean()}
