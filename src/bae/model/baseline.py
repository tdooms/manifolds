"""Linear top-k SAE baseline. Vector reconstruction (not bilinear), hard top-k
inside the encoder. Fits the parent's loss assembly via the decomposed reconstruction
triple — no per-class ``loss_fn`` override needed. Named ``Baseline`` because that's
its role in the paper: the linear-dictionary point of comparison against the bilinear
kinds (Primitive, Composite, Quadratic).
"""
import torch
from torch import nn

from bae.model.base import Autoencoder


class Baseline(Autoencoder, kind="baseline"):
    """k-sparse vector-recon SAE: ``encode(x) = topk(W_e x, k)``, ``decode(h) = W_d h``.
    Reports vector NMSE ``s = ‖x̂ - x‖² / ‖x‖²`` (``target = ‖x‖²``, not ``‖x‖⁴``)."""

    def __init__(self, config) -> None:
        super().__init__(config)
        if config.k is None or not 1 <= config.k <= config.d_latent:
            raise ValueError(f"Baseline.k must be in [1, d_latent={config.d_latent}]; got {config.k!r}")
        self.k = config.k
        self.encoder = nn.Linear(config.d_model, config.d_latent, bias=False)
        self.decoder = nn.Linear(config.d_latent, config.d_model, bias=False)

        nn.init.orthogonal_(self.encoder.weight)
        with torch.no_grad():
            self.decoder.weight.copy_(self.encoder.weight.T)                # tied init

    def encode(self, x):
        pre = self.encoder(x)
        top = pre.topk(self.k, dim=-1)
        f = torch.zeros_like(pre)
        f.scatter_(-1, top.indices, top.values)
        return f

    def reconstruction(self, latent, x):
        """``(‖dec(h)‖², ⟨dec(h), x⟩, ‖x‖²)`` — gives the parent's ``loss_fn`` an error of
        ``‖dec(h) − x‖² / ‖x‖²`` (vector recon, not bilinear)."""
        recon = self.decoder(latent)
        recon_sq = recon.square().sum(-1)
        cross = (recon * x).sum(-1)
        target = x.square().sum(-1)
        return recon_sq, cross, target
