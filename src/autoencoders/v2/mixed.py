import torch

from torch import nn
from quimb.tensor import Tensor

from itertools import combinations_with_replacement
from autoencoders.base import Autoencoder, Config
from autoencoders.utils import tiled_product, density

class Mixed(Autoencoder, kind="mixed", version=2):
    """A tensor-based autoencoder class which mixes its features.

    The mixing matrix ``down`` is sparsified externally with ``Sparsifier``;
    no weight-density penalty is applied here.
    """
    def __init__(self, config) -> None:
        super().__init__(config)
        self.tiles = config.tiles
        self.inds = list(combinations_with_replacement(range(0, config.tiles), 2))

        self.left = nn.Linear(config.d_model, config.d_features, bias=True)
        self.right = nn.Linear(config.d_model, config.d_features, bias=True)
        self.down = nn.Linear(config.d_features, config.d_composites, bias=False)

        torch.nn.init.orthogonal_(self.left.weight.data)
        torch.nn.init.orthogonal_(self.right.weight.data)
        torch.nn.init.orthogonal_(self.down.weight.data)

        torch.nn.init.zeros_(self.left.bias.data)
        torch.nn.init.zeros_(self.right.bias.data)

    @staticmethod
    def from_config(**kwargs):
        return Mixed(Config(kind="mixed", version=2, **kwargs))

    def network(self, mod='inp'):
        u = torch.stack([self.left.weight + self.right.weight, self.left.weight - self.right.weight], dim=0)

        return Tensor(u, inds=[f"s:{mod}", f'f:{mod}', 'i:0'], tags=['U']) \
             & Tensor(u, inds=[f"s:{mod}", f'f:{mod}', 'i:1'], tags=['U']) \
             & Tensor(torch.tensor([1, -1], **self._like()) / 4.0, inds=[f's:{mod}'], tags=['S'])

    def forward(self, x):
        x = x * x.square().mean(dim=-1, keepdim=True).rsqrt()
        return self.left(x) * self.right(x)

    @torch.compile(fullgraph=True)
    def loss_fn(self, x, mask, scale):
        # Compute features and the mixed bottleneck representation
        f = self(x).flatten(0, -2)
        h = nn.functional.linear(f, self.down.weight)
        g = nn.functional.linear(h, self.down.weight.T)

        d = density(f, dim=0).mean()
        reg = scale * self.config.hoyer * d

        # Compute the reconstruction error over the augmented product space
        l = torch.cat([self.left.bias[:, None], self.left.weight], dim=1)
        r = torch.cat([self.right.bias[:, None], self.right.weight], dim=1)
        recons = tiled_product(g, l, r, self.tiles, self.inds)
        cross = h.square().sum(-1)

        # MSE per element of the (d+1)² augmented matrix; equals SSE/||X||² in [0,1] under RMS-norm.
        n = self.config.d_model + 1
        error = ((recons - 2 * cross + n * n) * mask.flatten()).sum() / (n * n * mask.sum())
        return error + reg, {"train/mse": error, "train/hoyer": d}
