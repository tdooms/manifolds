"""Magnitude top-k sparsity with a scheduler-style API.

``k`` anneals ``numel → topk·numel`` over the first ``warmup`` fraction of
training, is re-picked every step until ``finetune``, then frozen. Use
it like an LR scheduler::

    sparsifier = Sparsifier(linears, topk=0.1, total_steps=1024)
    for _ in range(1024):
        loss.backward()
        optimizer.step()
        sparsifier.step()
    sparsifier.freeze()    # bake the mask into the raw weights
"""
import torch
from torch import nn
from torch.nn.utils import parametrize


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
    def __init__(self, linears, topk, total_steps,
                 mask_fn=topk_mask, warmup=0.2, finetune=0.2, power=2.0):
        self.mask_fn = mask_fn
        self.topk = topk
        self.power = power
        self.warmup_end = int(warmup * total_steps)
        self.finetune_start = int((1 - finetune) * total_steps)
        self._step = 0
        self.items = []
        if topk >= 1.0:
            return
        for lin in linears:
            m = _Mask(lin.weight)
            parametrize.register_parametrization(lin, "weight", m)
            self.items.append((lin, m.mask, lin.parametrizations.weight.original))

    @property
    def nnz(self) -> float:
        """Average non-zeros per output row of the first parametrized linear."""
        return self.items[0][1].sum(dim=-1).float().mean().item() if self.items else float('nan')

    @torch.no_grad()
    def step(self):
        self._step += 1
        if self._step >= self.finetune_start:
            return
        t = min(1.0, self._step / max(1, self.warmup_end))
        keep_frac = self.topk + (1 - self.topk) * (1 - t) ** self.power
        for _, mask, w in self.items:
            k = round(w.numel() * keep_frac)
            mask.copy_(self.mask_fn(w, k))

    def freeze(self):
        """Bake the mask into the raw weights; drop the parametrizations."""
        for lin, *_ in self.items:
            parametrize.remove_parametrizations(lin, "weight", leave_parametrized=True)
