"""Combined bilinear AE: Mixed + ordered. Cumulative-prefix loss over composites factors as
``hᵀ(K ⊙ G)h`` where ``K`` is the d_c×d_c composite kernel and ``G[i,j] = (d_c−max(i,j))/d_c``.
The composites are ordered by importance — first composites carry more reconstruction weight.
"""
import torch
from quimb.tensor import Tensor
from torch import nn

from autoencoders.utils import composite_kernel, density
from autoencoders.v2._bilinear import BilinearAE


class Combined(BilinearAE, kind="combined"):
    def __init__(self, config) -> None:
        super().__init__(config)
        d_c = config.d_composites
        ints = torch.arange(1, d_c + 1, dtype=torch.float).flip(0)
        idx = torch.arange(d_c, dtype=torch.float)
        self.counts = nn.Buffer(ints / d_c, persistent=False)
        self.gram = nn.Buffer(1.0 - torch.maximum(idx[:, None], idx[None, :]) / d_c, persistent=False)
        self.down = nn.Linear(config.d_features, d_c, bias=False)
        torch.nn.init.orthogonal_(self.down.weight.data)

    @property
    def sparsify(self):
        return [self.down]

    def network(self, mod="inp"):
        u = self._polarised()
        return (
            Tensor(u, inds=[f"s:{mod}", f"f:{mod}", "i:0"], tags=["U"])
            & Tensor(u, inds=[f"s:{mod}", f"f:{mod}", "i:1"], tags=["U"])
            & Tensor(self.down.weight, inds=[f"h:{mod}", f"f:{mod}"], tags=["D"])
            & Tensor(torch.tensor([1, -1], **self._like()) / 4.0, inds=[f"s:{mod}"], tags=["S"])
        )

    @torch.compile(fullgraph=True)
    def loss_fn(self, x, scale):
        f = self.left(x) * self.right(x)
        h = self.down(f)

        kernel = composite_kernel(self.down.weight, self.left.weight, self.right.weight, self.tiles, self.inds)
        recon_sq = ((h @ (kernel * self.gram)) * h).sum(-1)
        cross = (h.square() * self.counts).sum(-1)
        target = x.square().sum(-1).square()
        error = ((recon_sq - 2 * cross + target) / target.clamp_min(1e-6)).mean()

        n = kernel.shape[0]
        penalty = 1.0 - kernel.diagonal().sum().pow(2) / (n * kernel.pow(2).sum().clamp_min(1e-8))
        dens = density(h, dim=0).mean()
        reg = scale * (self.config.hoyer * dens + self.config.penalty * penalty)
        return error + reg, {"train/mse": error, "train/hoyer": dens, "train/penalty": penalty}
