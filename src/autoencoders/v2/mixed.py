from itertools import combinations_with_replacement

import torch
from quimb.tensor import Tensor
from torch import nn

from autoencoders.base import Autoencoder, Config
from autoencoders.utils import density, tiled_product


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

        torch.nn.init.orthogonal_(self.left.weight.data)
        torch.nn.init.orthogonal_(self.right.weight.data)
        torch.nn.init.orthogonal_(self.down.weight.data)

    @staticmethod
    def from_config(**kwargs):
        return Mixed(Config(kind="mixed", version=2, **kwargs))

    def network(self, mod='inp'):
        u = torch.stack([self.left.weight + self.right.weight, self.left.weight - self.right.weight], dim=0)

        return Tensor(u, inds=[f"s:{mod}", f'f:{mod}', 'i:0'], tags=['U']) \
             & Tensor(u, inds=[f"s:{mod}", f'f:{mod}', 'i:1'], tags=['U']) \
             & Tensor(torch.tensor([1, -1], **self._like()) / 4.0, inds=[f's:{mod}'], tags=['S'])

    def forward(self, x):
        x = self.preprocess(x)
        return self.left(x) * self.right(x)

    @torch.no_grad()
    def canonicalize(self):
        """Push per-feature L/R row norms into D's columns; pin sign so ⟨L̂_j, R̂_j⟩ ≥ 0.

        Pure gauge transformation — preserves forward, loss, and form B_k. After this call
        ‖L_j‖ = ‖R_j‖ = 1 for all j, and D's columns carry the canonical scale (= D̃ in the
        analysis). Mutates the underlying ``down.original`` when the sparsifier has parametrised
        ``down.weight``, so the next ``sparsifier.step()`` re-picks top-k by effective contribution.
        """
        sL = self.left.weight.norm(dim=1, keepdim=True).clamp_min(1e-30)
        sR = self.right.weight.norm(dim=1, keepdim=True).clamp_min(1e-30)
        self.left.weight.div_(sL)
        self.right.weight.div_(sR)
        s = (sL * sR).squeeze()
        down_w = (self.down.parametrizations.weight.original
                  if hasattr(self.down, "parametrizations") else self.down.weight)
        down_w.mul_(s.to(down_w))

        sign = (self.left.weight * self.right.weight).sum(-1).sign()
        sign[sign == 0] = 1                                                        # untouched if exactly orthogonal
        self.right.weight.mul_(sign.unsqueeze(-1))
        down_w.mul_(sign.to(down_w))

    @torch.compile(fullgraph=True)
    def loss_fn(self, x, mask, scale):
        x = self.preprocess(x).flatten(0, -2)

        f = self.left(x) * self.right(x)
        h = self.down(f)
        g = h @ self.down.weight

        # Per-token cosine-sim distance: ‖recon − xxᵀ‖² / ‖xxᵀ‖²  ∈ [0, 1].
        recon_sq = tiled_product(g, self.left.weight, self.right.weight, self.tiles, self.inds)
        cross    = h.square().sum(-1)
        target   = x.square().sum(-1).square()                                     # ‖xxᵀ‖² = ‖x‖⁴ per token

        error = ((recon_sq - 2 * cross + target) / target.clamp_min(1e-6) * mask.flatten()).sum() / mask.sum()
        dens  = density(f, dim=0).mean()
        return error + scale * self.config.hoyer * dens, {"train/mse": error, "train/hoyer": dens}
