"""Standard top-k sparse autoencoder. Vector reconstruction (not bilinear), hard top-k
inside the encoder. Fits the parent's loss assembly via the decomposed reconstruction
triple — no per-class ``loss_fn`` override needed.
"""
import torch
from torch import nn

from autoencoders.base import Autoencoder


class TopK(Autoencoder, kind="topk"):
    """Standard k-sparse vector-recon SAE: ``encode(x) = topk(W_e x, k)``,
    ``decode(h) = W_d h``. Reports vector NMSE ``s = ‖x̂ - x‖² / ‖x‖²`` (the
    ``reconstruction`` triple uses ``target = ‖x‖²``, not ``‖x‖⁴`` — see paper §D
    for the closed-form conversion to product-space units)."""

    def __init__(self, config) -> None:
        super().__init__(config)
        self.k = config.k
        self.encoder = nn.Linear(config.d_model, config.d_latent, bias=False)
        self.decoder = nn.Linear(config.d_latent, config.d_model, bias=False)
        self.offset = nn.Parameter(torch.zeros(config.d_latent))

        torch.nn.init.orthogonal_(self.encoder.weight)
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
