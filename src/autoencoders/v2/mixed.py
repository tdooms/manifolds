from itertools import combinations_with_replacement

import torch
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
        """Tensor-network factorisation of B_k = Σⱼ D[k,j]·(lⱼrⱼᵀ + rⱼlⱼᵀ)/2 via polarisation:
        ``2·sym(l,r) = ((l+r)(l+r)ᵀ − (l−r)(l−r)ᵀ)/2``. Open indices: ``h:{mod}`` (composite
        axis) and ``i:0``, ``i:1`` (two d_model legs). Used downstream for cross-AE similarity.
        """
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
        x = x.flatten(0, -2)                                                # collapse arbitrary leading batch dims
        f = self.left(x) * self.right(x)
        h = self.down(f)
        g = h @ self.down.weight

        # Per-token cosine-sim distance: ‖recon − xxᵀ‖² / ‖xxᵀ‖²  ∈ [0, 1].
        recon_sq = tiled_product(g, self.left.weight, self.right.weight, self.tiles, self.inds)
        cross = h.square().sum(-1)
        target = x.square().sum(-1).square()                                # ‖xxᵀ‖² = ‖x‖⁴ per token
        error = ((recon_sq - 2 * cross + target) / target.clamp_min(1e-6)).mean()

        # Translation-invariant Hoyer with mean(d^p) aggregation — see HOYER_POWER docstring.
        d = density(h + self.offset, dim=0)
        return error + scale * self.config.hoyer * d.pow(HOYER_POWER).mean(), \
               {"train/mse": error, "train/hoyer": d.mean()}
