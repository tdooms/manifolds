"""Standard top-k sparse autoencoder. Vector reconstruction (not bilinear), hard top-k
inside the encoder. Fits the parent's loss assembly via the decomposed reconstruction
triple — no per-class ``loss_fn`` override needed.
"""
import torch
from torch import nn

from autoencoders.base import Autoencoder, format_hoyer


class TopK(Autoencoder, kind="topk"):
    def __init__(self, config) -> None:
        super().__init__(config)
        self.k = config.k
        self.encoder = nn.Linear(config.d_model, config.d_latent, bias=False)
        self.decoder = nn.Linear(config.d_latent, config.d_model, bias=False)
        self.offset = nn.Parameter(torch.zeros(config.d_latent))

        torch.nn.init.orthogonal_(self.encoder.weight)
        with torch.no_grad():
            self.decoder.weight.copy_(self.encoder.weight.T)                # tied init

    @staticmethod
    def format_name(config) -> str:
        """Canonical save-folder name. ``x{d_latent//d_model}-k{k}-{hoyer}-{tags}``."""
        exp = config.d_latent // config.d_model
        parts = [config.kind, f"l{config.layer:02d}", f"x{exp}", f"k{config.k}",
                 format_hoyer(config.hoyer), *config.tags]
        return "-".join(parts)

    @property
    def name(self) -> str:
        return self.format_name(self.config)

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
