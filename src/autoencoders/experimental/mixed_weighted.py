"""Hoyer-on-weights variant of Mixed: per-row Hoyer regulariser on ``D`` plus straight-through
hard-threshold pruning during forward. The discrete prune sees the activations the AE will
deploy with; the regulariser pulls raw ``D`` toward sparsity; STE lets gradients flow through
the dropped entries as if the mask weren't there. ``prune()`` at save time bakes the cut.
"""
import torch

from autoencoders.base import Config
from autoencoders.utils import density, tiled_product
from autoencoders.v2.mixed import HOYER_POWER, Mixed

PRUNE_TAU = 0.05                                                            # per-row: keep if |D| ≥ τ · row max


def ste_prune(D: torch.Tensor, tau: float = PRUNE_TAU) -> torch.Tensor:
    """Forward: ``D · mask`` with mask = (|D| ≥ τ · row max). Backward: gradient flows through D."""
    threshold = D.abs().amax(dim=-1, keepdim=True) * tau
    mask = (D.abs() >= threshold).to(D.dtype)
    return D + (D * mask - D).detach()


class MixedWeighted(Mixed, kind="mixed-weighted", version=2):
    @staticmethod
    def from_config(**kwargs):
        return MixedWeighted(Config(kind="mixed-weighted", version=2, **kwargs))

    @torch.compile(fullgraph=True)
    def loss_fn(self, x, scale):
        assert x.dim() == 2, "MixedWeighted.loss_fn expects flat (n, d_model)"
        f = self.left(x) * self.right(x)
        down = ste_prune(self.down.weight)
        h = f @ down.T
        g = h @ down

        recon_sq = tiled_product(g, self.left.weight, self.right.weight, self.tiles, self.inds)
        cross = h.square().sum(-1)
        target = x.square().sum(-1).square()
        error = ((recon_sq - 2 * cross + target) / target.clamp_min(1e-6)).mean()

        d_h = density(h + self.offset, dim=0)
        d_w = density(self.down.weight.flatten())                           # flat Hoyer over all D — global, not per-row
        nnz = (self.down.weight.abs() >= self.down.weight.abs().amax(dim=-1, keepdim=True) * PRUNE_TAU).float().mean()
        reg = (scale * self.config.hoyer * d_h.pow(HOYER_POWER).mean()
               + scale * self.config.hoyer_w * d_w.mean())
        return error + reg, \
               {"train/mse": error, "train/hoyer": d_h.mean(), "train/hoyer_w": d_w.mean(), "train/nnz": nnz}

    @torch.no_grad()
    def prune(self, tau: float = PRUNE_TAU):
        """Bake the STE mask into raw weights — call once before save."""
        down = self.down.weight
        threshold = down.abs().amax(dim=-1, keepdim=True) * tau
        down.copy_(torch.where(down.abs() >= threshold, down, torch.zeros_like(down)))
