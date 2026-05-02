"""Ordered bilinear AE: cumulative-prefix loss over the d_features latents collapses (via the
masked-kernel trick) to ``fᵀ((LLᵀ) ⊙ (RRᵀ) ⊙ G)f`` with ``G[i,j] = (d−max(i,j))/d``. Early
features carry more reconstruction weight, so an importance ordering emerges. Density is
``htail``-weighted in the regulariser to match.
"""
import torch
from quimb.tensor import Tensor
from torch import nn

from autoencoders.utils import density, tiled_masked_product
from autoencoders.v2._bilinear import BilinearAE


class Ordered(BilinearAE, kind="ordered"):
    def __init__(self, config) -> None:
        super().__init__(config)
        ints = torch.arange(1, config.d_features + 1, dtype=torch.float).flip(0)
        self.counts = nn.Buffer(ints / config.d_features, persistent=False)
        self.htail = nn.Buffer(ints.reciprocal().cumsum(0).flip(0), persistent=False)

    def network(self, mod="inp"):
        u = self._polarised()
        return (
            Tensor(u, inds=[f"s:{mod}", f"f:{mod}", "i:0"], tags=["U"])
            & Tensor(u, inds=[f"s:{mod}", f"f:{mod}", "i:1"], tags=["U"])
            & Tensor(torch.tensor([1, -1], **self._like()) / 4.0, inds=[f"s:{mod}"], tags=["S"])
        )

    @torch.compile(fullgraph=True)
    def loss_fn(self, x, scale):
        f = self.left(x) * self.right(x)
        recon_sq = tiled_masked_product(f, self.left.weight, self.right.weight, self.tiles, self.inds)
        cross = (f.square() * self.counts).sum(-1)
        target = x.square().sum(-1).square()
        error = ((recon_sq - 2 * cross + target) / target.clamp_min(1e-6)).mean()

        dens = density(f, dim=0)
        return error + scale * self.config.hoyer * (dens * self.htail).mean(), \
               {"train/mse": error, "train/hoyer": dens.mean()}
