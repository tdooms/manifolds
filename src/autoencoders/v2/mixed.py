from itertools import combinations_with_replacement

import torch
from quimb.tensor import Tensor
from torch import nn

from autoencoders.base import Autoencoder, Config
from autoencoders.utils import density, tiled_product

# Hoyer aggregation: mean(density^HOYER_POWER). p=1 is the unweighted mean; p>1 puts quadratically
# (or higher) more gradient pressure on dense composites, flattening the per-composite distribution.
HOYER_POWER = 2


class Mixed(Autoencoder, kind="mixed", version=2):
    """A tensor-based autoencoder class which mixes its features.

    The mixing matrix ``down`` is sparsified externally with ``Sparsifier``;
    no weight-density penalty is applied here.
    """
    def __init__(self, config) -> None:
        super().__init__(config)
        self.tiles = config.tiles
        self.inds = list(combinations_with_replacement(range(0, config.tiles), 2))

        self.left = nn.Linear(config.d_model, config.d_features, bias=False)
        self.right = nn.Linear(config.d_model, config.d_features, bias=False)
        self.down = nn.Linear(config.d_features, config.d_composites, bias=False)
        # Per-composite shift inside the Hoyer regulariser only — gives translation-invariant sparsity.
        # Optimiser pushes offset toward −mean(h_k), so density measures shape, not absolute concentration.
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
        u = torch.stack([self.left.weight + self.right.weight, self.left.weight - self.right.weight], dim=0)
        return (
            Tensor(u, inds=[f"s:{mod}", f"f:{mod}", "i:0"], tags=["U"])
            & Tensor(u, inds=[f"s:{mod}", f"f:{mod}", "i:1"], tags=["U"])
            & Tensor(torch.tensor([1, -1], **self._like()) / 4.0, inds=[f"s:{mod}"], tags=["S"])
        )

    def forward(self, x):
        x = self.preprocess(x)
        return self.left(x) * self.right(x)

    @torch.compile(fullgraph=True)
    def loss_fn(self, x, mask, scale):
        x = self.preprocess(x).flatten(0, -2)

        f = self.left(x) * self.right(x)
        h = self.down(f)
        g = h @ self.down.weight

        # Per-token cosine-sim distance: ‖recon − xxᵀ‖² / ‖xxᵀ‖²  ∈ [0, 1].
        recon_sq = tiled_product(g, self.left.weight, self.right.weight, self.tiles, self.inds)
        cross = h.square().sum(-1)
        target = x.square().sum(-1).square()  # ‖xxᵀ‖² = ‖x‖⁴ per token

        error = ((recon_sq - 2 * cross + target) / target.clamp_min(1e-6) * mask.flatten()).sum() / mask.sum()
        # Translation-invariant Hoyer with mean(d^p) aggregation — see HOYER_POWER docstring.
        d = density(h + self.offset, dim=0)
        dens = d.pow(HOYER_POWER).mean()
        return error + scale * self.config.hoyer * dens, {"train/mse": error, "train/hoyer": d.mean()}
