"""Magnitude top-k sparsity with a scheduler-style API.

The kept fraction anneals ``1.0 → nnz`` over the first ``warmup`` fraction of
training, is re-picked every step until ``finetune``, then frozen. Use
it like an LR scheduler::

    sparsifier = Sparsifier(linears, nnz=0.1, total_steps=1024)        # 10% kept by end
    for _ in range(1024):
        loss.backward()
        optimizer.step()
        sparsifier.step()
    sparsifier.freeze()    # bake the mask into the raw weights
"""
import torch
from torch import nn
from torch.nn.utils import parametrize

# Polynomial decay exponent for `keep_frac = nnz + (1-nnz)*(1-t)^POWER`. Higher = drops weights
# faster mid-warmup, gentler landing as t → 1 (smaller |slope| near the target).
POWER = 3.0


def topk_mask(w, k):
    """Binary top-k indicator on |w|."""
    threshold = w.abs().flatten().topk(k).values[-1]
    return (w.abs() >= threshold).float()


class _Mask(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.mask = nn.Buffer(torch.ones_like(w))

    def forward(self, w):
        return w * self.mask


class Sparsifier:
    def __init__(self, linears, nnz, total_steps,
                 mask_fn=topk_mask, warmup=0.2, finetune=0.2):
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
        """Current fraction of weights kept by the first parametrized mask, in [0, 1]. 1.0 when off."""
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
        """Bake the mask into the raw weights; drop the parametrizations."""
        for lin, *_ in self.items:
            parametrize.remove_parametrizations(lin, "weight", leave_parametrized=True)
