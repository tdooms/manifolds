"""Standard top-k sparse autoencoder. Vector reconstruction (not outer-product), hard top-k
inside the encoder. No external Sparsifier, no Hoyer penalty in the loss — kept as a baseline.
"""
import torch
from torch import nn

from autoencoders.base import Autoencoder, Config
from autoencoders.utils import density


class TopK(Autoencoder, kind="topk", version=2):
    def __init__(self, config) -> None:
        super().__init__(config)
        self.k = config.k or 64
        self.encoder = nn.Linear(config.d_model, config.d_features, bias=False)
        self.decoder = nn.Linear(config.d_features, config.d_model, bias=False)
        torch.nn.init.orthogonal_(self.encoder.weight)
        with torch.no_grad():
            self.decoder.weight.copy_(self.encoder.weight.T)                # tied init

    @staticmethod
    def from_config(**kwargs):
        return TopK(Config(kind="topk", version=2, **kwargs))

    def network(self, mod="inp"):
        raise NotImplementedError("TopK SAE has no tensor-network factorisation.")

    def _topk(self, pre):
        top = pre.topk(self.k, dim=-1)
        f = torch.zeros_like(pre)
        f.scatter_(-1, top.indices, top.values)
        return f

    def forward(self, x):
        assert x.dim() == 2, "TopK expects flat (n, d_model)"
        return self._topk(self.encoder(x))

    @torch.compile(fullgraph=True)
    def loss_fn(self, x, scale):
        assert x.dim() == 2, "TopK.loss_fn expects flat (n, d_model)"
        f = self._topk(self.encoder(x))
        recon = self.decoder(f)

        target = x.square().sum(-1)
        error = ((recon - x).square().sum(-1) / target.clamp_min(1e-6)).mean()
        dens = density(f, dim=0).mean()
        return error, {"train/mse": error, "train/hoyer": dens}
