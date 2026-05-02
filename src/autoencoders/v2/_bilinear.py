"""Shared bilinear-encoder scaffold for v2 AEs.

Subclasses (Vanilla, Mixed, Ordered, Combined) inherit ``__init__`` (tiles, index pairs,
orthogonally-initialised L/R) and ``forward`` (``f = (Lx)·(Rx)``). They add a decoder
(``self.down`` for Mixed/Combined; none for Vanilla/Ordered) and a kind-specific
``loss_fn`` / ``network``.
"""
from itertools import combinations_with_replacement

import torch
from torch import nn

from autoencoders.base import Autoencoder


class BilinearAE(Autoencoder):
    """v2 bilinear encoder: ``f = (Lx)·(Rx)`` with tiled L, R for memory-bounded outer products."""
    def __init__(self, config) -> None:
        super().__init__(config)
        self.tiles = config.tiles
        self.inds = list(combinations_with_replacement(range(config.tiles), 2))
        self.left = nn.Linear(config.d_model, config.d_features, bias=False)
        self.right = nn.Linear(config.d_model, config.d_features, bias=False)
        torch.nn.init.orthogonal_(self.left.weight.data)
        torch.nn.init.orthogonal_(self.right.weight.data)

    def forward(self, x):
        assert x.dim() == 2, f"v2 AEs expect token-flat (n, d_model); got {tuple(x.shape)}"
        return self.left(x) * self.right(x)

    def _polarised(self):
        """``stack([L+R, L-R])`` — used by every subclass's ``network()`` to express
        ``B_k = (l_k r_kᵀ + r_k l_kᵀ)/2`` via polarisation."""
        return torch.stack([self.left.weight + self.right.weight,
                            self.left.weight - self.right.weight], dim=0)
