from itertools import combinations_with_replacement

import torch
from torch import nn

from autoencoders.base import Autoencoder, Config
from autoencoders.utils import composite_kernel, density


class Combined(Autoencoder, kind="combined", version=2):
    """Mixed + ordered: mix via D, order on the composites h = Df.

    The cumulative loss
        SSE_cum = (1/d_c) Σ_k ||B⊤D⊤(h ⊙ m_k) - X||²
    factors as h⊤ (K ⊙ G) h with K = D B B⊤ D⊤ (the d_c × d_c composite
    kernel) and G[i,j] = (d_c - max(i,j))/d_c. This orders the composites —
    the meaningful latents of the mixed architecture — instead of v0's
    masking of the post-mixing g = D⊤Df, which had no clean prefix
    interpretation.
    """
    def __init__(self, config) -> None:
        super().__init__(config)
        self.tiles = config.tiles
        self.inds = list(combinations_with_replacement(range(0, config.tiles), 2))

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
        from quimb.tensor import Tensor                                     # heavy import; defer to call site
        u = torch.stack([self.left.weight + self.right.weight, self.left.weight - self.right.weight], dim=0)
        return (
            Tensor(u, inds=[f"s:{mod}", f"f:{mod}", "i:0"], tags=["U"])
            & Tensor(u, inds=[f"s:{mod}", f"f:{mod}", "i:1"], tags=["U"])
            & Tensor(self.down.weight, inds=[f"h:{mod}", f"f:{mod}"], tags=["D"])
            & Tensor(torch.tensor([1, -1], **self._like()) / 4.0, inds=[f"s:{mod}"], tags=["S"])
        )

    def forward(self, x):
        return self.left(x) * self.right(x)

    @torch.compile(fullgraph=True)
    def loss_fn(self, x, scale):
        x = x.flatten(0, -2)
        f = self.left(x) * self.right(x)
        h = self.down(f)

        # Per-token cosine-sim distance over the cumulative composite reconstruction.
        K = composite_kernel(self.down.weight, self.left.weight, self.right.weight, self.tiles, self.inds)
        recon_sq = (h @ (K * self.gram) * h).sum(-1)
        cross = (h.square() * self.counts).sum(-1)
        target = x.square().sum(-1).square()                                # ‖xxᵀ‖² = ‖x‖⁴ per token
        error = ((recon_sq - 2 * cross + target) / target.clamp_min(1e-6)).mean()

        dens = density(h, dim=0).mean()                                     # bottleneck-level Hoyer
        return error + scale * self.config.hoyer * dens, {"train/mse": error, "train/hoyer": dens}
