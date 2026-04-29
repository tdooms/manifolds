"""Magnitude top-k sparsity with a scheduler-style API. Kept fraction anneals ``1.0 → nnz``
over the first ``warmup`` of training, is re-picked every step until ``finetune``, then frozen.
"""
import torch
from torch import nn
from torch.nn.utils import parametrize

POWER = 2.0                                                                # (1-t)^POWER decay; gentler landing as t↑


def topk_mask(w, k):
    """Binary top-k indicator on |w| — exactly k ones, ties broken by index order."""
    _, idx = w.abs().flatten().topk(k)
    mask = torch.zeros(w.numel(), device=w.device, dtype=torch.float)
    mask[idx] = 1.0
    return mask.view_as(w)


class _Mask(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.mask = nn.Buffer(torch.ones_like(w))

    def forward(self, w):
        return w * self.mask


class Sparsifier:
    def __init__(self, linears, nnz, total_steps, mask_fn=topk_mask, warmup=0.5, finetune=0.2):
        self.mask_fn = mask_fn
        self.target_nnz = nnz
        self.warmup_end = int(warmup * total_steps)
        self.finetune_start = int((1 - finetune) * total_steps)
        self._step = 0
        self.items = []
        if nnz >= 1.0:
            return
        for lin in linears:
            m = _Mask(lin.weight)
            parametrize.register_parametrization(lin, "weight", m)
            self.items.append((lin, m.mask, lin.parametrizations.weight.original))

    @property
    def nnz(self) -> float:
        """Live fraction of weights kept; 1.0 when sparsifier is off."""
        return self.items[0][1].float().mean().item() if self.items else 1.0

    @torch.no_grad()
    def step(self):
        self._step += 1
        if self._step >= self.finetune_start:
            return
        t = min(1.0, self._step / max(1, self.warmup_end))
        keep_frac = self.target_nnz + (1 - self.target_nnz) * (1 - t) ** POWER
        for _, mask, w in self.items:
            k = round(w.numel() * keep_frac)
            mask.copy_(self.mask_fn(w, k))

    def freeze(self):
        """Bake the mask into the raw weight; drop the parametrization wrapper."""
        for lin, *_ in self.items:
            parametrize.remove_parametrizations(lin, "weight", leave_parametrized=True)
