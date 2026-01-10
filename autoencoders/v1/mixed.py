import torch

from torch import nn
from quimb.tensor import Tensor

from itertools import combinations_with_replacement
from autoencoders.base import Autoencoder, Config
from autoencoders.utils import tiled_product, density

class Mixed(Autoencoder, kind="mixed", version=1):
    """A tensor-based autoencoder class which mixes its features."""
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
        return Mixed(Config(kind="mixed", version=1, **kwargs))
    
    def network(self, mod='inp'):
        u = torch.stack([self.left.weight + self.right.weight, self.left.weight - self.right.weight], dim=0)

        return Tensor(u, inds=[f"s:{mod}", f'f:{mod}', 'i:0'], tags=['U']) \
             & Tensor(u, inds=[f"s:{mod}", f'f:{mod}', 'i:1'], tags=['U']) \
             & Tensor(torch.tensor([1, -1], **self._like()) / 4.0, inds=[f's:{mod}'], tags=['S'])

    def forward(self, x):
        x = x * x.square().sum(dim=-1, keepdim=True).rsqrt()
        return self.left(x) * self.right(x)

    @torch.compile(fullgraph=True)
    def loss_fn(self, x, mask, scale):
        # Mask input and compute features and their hoyer density
        f = self(x).flatten(0, -2)
        h = nn.functional.linear(f, self.down.weight)
        g = nn.functional.linear(h, self.down.weight.T)
        
        freg = density(f, dim=0).mean()
        wreg = density(self.down.weight.T @ self.down.weight, dim=0).mean()
        reg = scale * (self.config.alpha * freg + self.config.beta * wreg)

        # Compute the reconstruction error terms
        l = torch.cat([self.left.bias[:, None], self.left.weight], dim=1)
        r = torch.cat([self.right.bias[:, None], self.right.weight], dim=1)
        recons = tiled_product(g, l, r, self.tiles, self.inds)
        cross = h.square().sum(-1)

        # Compute the mean of the reconstruction errors
        error = ((recons - 2 * cross + 4.0) * mask.flatten()).sum() / (4.0 * mask.sum())
        return error + reg, dict(mse=error, reg=reg)