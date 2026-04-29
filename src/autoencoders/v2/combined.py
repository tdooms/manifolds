"""Combined bilinear AE: Mixed + ordered. Cumulative-prefix loss over composites factors as
``hᵀ(K ⊙ G)h`` where ``K`` is the d_c×d_c composite kernel and ``G[i,j] = (d_c−max(i,j))/d_c``.
The composites are ordered by importance — first composites carry more reconstruction weight.
"""
from itertools import combinations_with_replacement

import torch
from torch import nn

from autoencoders.base import Autoencoder, Config
from autoencoders.utils import composite_kernel, density


class Combined(Autoencoder, kind="combined", version=2):
    def __init__(self, config) -> None:
        super().__init__(config)
        self.tiles = config.tiles
        self.inds = list(combinations_with_replacement(range(config.tiles), 2))

        d_c = config.d_composites
        ints = torch.arange(1, d_c + 1, dtype=torch.float).flip(0)
        idx = torch.arange(d_c, dtype=torch.float)
        self.counts = nn.Buffer(ints / d_c, persistent=False)
        self.gram = nn.Buffer(1.0 - torch.maximum(idx[:, None], idx[None, :]) / d_c, persistent=False)

        self.left = nn.Linear(config.d_model, config.d_features, bias=False)
        self.right = nn.Linear(config.d_model, config.d_features, bias=False)
        self.down = nn.Linear(config.d_features, d_c, bias=False)

        torch.nn.init.orthogonal_(self.left.weight.data)
        torch.nn.init.orthogonal_(self.right.weight.data)
        torch.nn.init.orthogonal_(self.down.weight.data)

    @staticmethod
    def from_config(**kwargs):
        return Combined(Config(kind="combined", version=2, **kwargs))

    @property
    def sparsify(self):
        return [self.down]

    def network(self, mod="inp"):
        from quimb.tensor import Tensor
        u = torch.stack([self.left.weight + self.right.weight, self.left.weight - self.right.weight], dim=0)
        return (
            Tensor(u, inds=[f"s:{mod}", f"f:{mod}", "i:0"], tags=["U"])
            & Tensor(u, inds=[f"s:{mod}", f"f:{mod}", "i:1"], tags=["U"])
            & Tensor(self.down.weight, inds=[f"h:{mod}", f"f:{mod}"], tags=["D"])
            & Tensor(torch.tensor([1, -1], **self._like()) / 4.0, inds=[f"s:{mod}"], tags=["S"])
        )

    def forward(self, x):
        assert x.dim() == 2, "Combined expects flat (n, d_model)"
        return self.left(x) * self.right(x)

    @torch.compile(fullgraph=True)
    def loss_fn(self, x, scale):
        assert x.dim() == 2, "Combined.loss_fn expects flat (n, d_model)"
        f = self.left(x) * self.right(x)
        h = self.down(f)

        kernel = composite_kernel(self.down.weight, self.left.weight, self.right.weight, self.tiles, self.inds)
        recon_sq = (h @ (kernel * self.gram) * h).sum(-1)
        cross = (h.square() * self.counts).sum(-1)
        target = x.square().sum(-1).square()
        error = ((recon_sq - 2 * cross + target) / target.clamp_min(1e-6)).mean()

        n = kernel.shape[0]
        penalty = 1.0 - kernel.diagonal().sum().pow(2) / (n * kernel.pow(2).sum().clamp_min(1e-8))
        dens = density(h, dim=0).mean()
        reg = scale * (self.config.hoyer * dens + self.config.penalty * penalty)
        return error + reg, {"train/mse": error, "train/hoyer": dens, "train/penalty": penalty}
