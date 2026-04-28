from itertools import combinations_with_replacement

import torch
from torch import nn

from autoencoders.base import Autoencoder, Config
from autoencoders.utils import density, tiled_masked_product


class Ordered(Autoencoder, kind="ordered", version=2):
    """Ordered bilinear autoencoder.

    Trains with a cumulative prefix reconstruction
        SSE_cum = (1/d) Σ_k ||B⊤(f ⊙ m_k) - X||²
    over the d_features latents. Early features carry more weight in the loss
    and an ordering by importance emerges. The whole sum collapses (via the
    masked-kernel trick) into a single bilinear form
        f⊤ ((LL⊤) ⊙ (RR⊤) ⊙ G) f, with G[i,j] = (d - max(i,j)) / d.
    """
    def __init__(self, config) -> None:
        super().__init__(config)
        self.tiles = config.tiles
        self.inds = list(combinations_with_replacement(range(0, config.tiles), 2))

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
        from quimb.tensor import Tensor                                     # heavy import; defer to call site
        u = torch.stack([self.left.weight + self.right.weight, self.left.weight - self.right.weight], dim=0)
        return (
            Tensor(u, inds=[f"s:{mod}", f"f:{mod}", "i:0"], tags=["U"])
            & Tensor(u, inds=[f"s:{mod}", f"f:{mod}", "i:1"], tags=["U"])
            & Tensor(torch.tensor([1, -1], **self._like()) / 4.0, inds=[f"s:{mod}"], tags=["S"])
        )

    def forward(self, x):
        return self.left(x) * self.right(x)

    @torch.compile(fullgraph=True)
    def loss_fn(self, x, scale):
        x = x.flatten(0, -2)
        f = self.left(x) * self.right(x)

        # Per-token cosine-sim distance over the cumulative-prefix reconstruction.
        recon_sq = tiled_masked_product(f, self.left.weight, self.right.weight, self.tiles, self.inds)
        cross = (f.square() * self.counts).sum(-1)
        target = x.square().sum(-1).square()                                # ‖xxᵀ‖² = ‖x‖⁴ per token
        error = ((recon_sq - 2 * cross + target) / target.clamp_min(1e-6)).mean()

        dens = density(f, dim=0)                                            # density per feature, htail-weighted
        return error + scale * self.config.hoyer * (dens * self.htail).mean(), \
               {"train/mse": error, "train/hoyer": dens.mean()}
