import torch

from torch import nn
from quimb.tensor import Tensor

from itertools import combinations_with_replacement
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

        self.left = nn.Linear(config.d_model, config.d_features, bias=True)
        self.right = nn.Linear(config.d_model, config.d_features, bias=True)
        self.down = nn.Linear(config.d_features, d_c, bias=False)

        torch.nn.init.orthogonal_(self.left.weight.data)
        torch.nn.init.orthogonal_(self.right.weight.data)
        torch.nn.init.orthogonal_(self.down.weight.data)
        torch.nn.init.zeros_(self.left.bias.data)
        torch.nn.init.zeros_(self.right.bias.data)

    @staticmethod
    def from_config(**kwargs):
        return Combined(Config(kind="combined", version=2, **kwargs))

    def network(self, mod='inp'):
        u = torch.stack([self.left.weight + self.right.weight, self.left.weight - self.right.weight], dim=0)

        return Tensor(u, inds=[f"s:{mod}", f'f:{mod}', 'i:0'], tags=['U']) \
             & Tensor(u, inds=[f"s:{mod}", f'f:{mod}', 'i:1'], tags=['U']) \
             & Tensor(self.down.weight, inds=[f'h:{mod}', f'f:{mod}'], tags=['D']) \
             & Tensor(torch.tensor([1, -1], **self._like()) / 4.0, inds=[f's:{mod}'], tags=['S'])

    def forward(self, x):
        x = x * x.square().mean(dim=-1, keepdim=True).rsqrt()
        return self.left(x) * self.right(x)

    @torch.compile(fullgraph=True)
    def loss_fn(self, x, mask, scale):
        f = self(x).flatten(0, -2)
        h = nn.functional.linear(f, self.down.weight)
        d = density(f, dim=0).mean()
        reg = scale * self.config.hoyer * d

        l = torch.cat([self.left.bias[:, None], self.left.weight], dim=1)
        r = torch.cat([self.right.bias[:, None], self.right.weight], dim=1)
        K = composite_kernel(self.down.weight, l, r, self.tiles, self.inds)

        recons = (h @ (K * self.gram) * h).sum(-1)
        cross = (h.square() * self.counts).sum(-1)

        # MSE per element of the (d+1)² augmented matrix; equals SSE/||X||² in [0,1] under RMS-norm.
        n = self.config.d_model + 1
        error = ((recons - 2 * cross + n * n) * mask.flatten()).sum() / (n * n * mask.sum())
        return error + reg, {"train/mse": error, "train/hoyer": d}
