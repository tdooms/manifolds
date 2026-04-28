"""Standard top-k sparse autoencoder.

Encodes ``x → W_enc x → TopK → W_dec → x̂``. Reconstructs the activation directly
(vector recon), not the outer product ``x ⊗ x`` like the BAE family. Loss is per-token
cosine-sim distance ``‖x̂ − x‖² / ‖x‖²`` ∈ [0, 1]; sparsity is enforced by the hard
top-k inside the encoder, no Hoyer penalty, no external Sparsifier.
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
            self.decoder.weight.copy_(self.encoder.weight.T)                    # tied init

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
        return self._topk(self.encoder(self.preprocess(x)))

    @torch.compile(fullgraph=True)
    def loss_fn(self, x, mask, scale):
        x = self.preprocess(x).flatten(0, -2)
        f = self._topk(self.encoder(x))
        recon = self.decoder(f)

        # Per-token cosine-sim distance ‖x̂ − x‖² / ‖x‖² ∈ [0, 1].
        target = x.square().sum(-1)
        error = ((recon - x).square().sum(-1) / target.clamp_min(1e-6) * mask.flatten()).sum() / mask.sum()
        # Reported for the progress bar; top-k makes the actual sparsity hard.
        dens = density(f, dim=-1).mean()
        return error, {"train/mse": error, "train/hoyer": dens}
