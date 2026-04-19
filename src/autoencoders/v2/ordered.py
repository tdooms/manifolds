import torch

from torch import nn
from quimb.tensor import Tensor

from itertools import combinations_with_replacement
from autoencoders.base import Autoencoder, Config
from autoencoders.utils import tiled_masked_product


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

        self.left = nn.Linear(config.d_model, config.d_features, bias=True)
        self.right = nn.Linear(config.d_model, config.d_features, bias=True)

        torch.nn.init.orthogonal_(self.left.weight.data)
        torch.nn.init.orthogonal_(self.right.weight.data)
        torch.nn.init.zeros_(self.left.bias.data)
        torch.nn.init.zeros_(self.right.bias.data)

    @staticmethod
    def from_config(**kwargs):
        return Ordered(Config(kind="ordered", version=2, **kwargs))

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
        f = self(x).flatten(0, -2)
        density = (f.norm(p=1, dim=0) / f.norm(p=2, dim=0) - 1.0) / (f.size(0)**0.5 - 1.0)
        reg = scale * self.config.hoyer * (density * self.htail).mean()

        l = torch.cat([self.left.bias[:, None], self.left.weight], dim=1)
        r = torch.cat([self.right.bias[:, None], self.right.weight], dim=1)
        recons = tiled_masked_product(f, l, r, self.tiles, self.inds)
        cross = (f.square() * self.counts).sum(-1)

        # MSE per element of the (d+1)² augmented matrix; equals SSE/||X||² in [0,1] under RMS-norm.
        n = self.config.d_model + 1
        error = ((recons - 2 * cross + n * n) * mask.flatten()).sum() / (n * n * mask.sum())
        return error + reg, {"train/mse": error, "train/hoyer": density.mean()}
