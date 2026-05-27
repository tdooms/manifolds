"""Magnitude top-K sparsity with a scheduler-style API. Kept fraction anneals
``1.0 → support`` over the first ``warmup`` of training, is re-picked every step
until ``finetune``, then frozen.

``targets`` is a list of ``(linear, importance_fn)`` pairs — typically ``ae.sparsify``.
Each ``importance_fn(w)`` returns per-entry importance scores (same shape as ``w``);
the Sparsifier top-K's those scores into the binary mask. Split between the WHAT
(importance, AE-side) and the HOW (top-K + scheduling + row floor, Sparsifier-side).

Boundary values are clean ranges, not magic disables:
* ``support=1.0`` ⇒ keep everything (mask stays all-ones; parametrise overhead remains).
  If you want no sparsification at all, don't construct a Sparsifier.
* ``row_floor=0`` ⇒ no floor (math falls through to a no-op naturally).
"""
import math

import torch
from beartype import beartype
from torch import Tensor, nn
from torch.nn.utils import parametrize


@beartype
def topk_mask(score: Tensor, k: int) -> Tensor:
    """Binary indicator on the ``k`` largest entries of ``score``. The Sparsifier
    feeds it ``importance_fn(w)`` — abs / gauge-invariant scoring etc. all happen
    AE-side via the ``sparsify`` contract, not here."""
    _, idx = score.flatten().topk(k)
    mask = torch.zeros(score.numel(), device=score.device, dtype=torch.float)
    mask[idx] = 1.0
    return mask.view_as(score)


class _Mask(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.mask = nn.Buffer(torch.ones_like(w))

    def forward(self, w):
        return w * self.mask


class Sparsifier:
    def __init__(self, targets, *, support, total_steps,
                 warmup=0.5, finetune=0.2, row_floor: int = 0,
                 schedule: str = "quadratic",
                 tail_support: float = 0.01, tail_fraction: float = 0.25,
                 smooth_log_gamma: float = math.sqrt(2.0)):
        self.target_support = support
        self.row_floor = row_floor
        self.warmup_end = int(warmup * total_steps)
        self.finetune_start = int((1 - finetune) * total_steps)
        self.schedule = schedule
        self.tail_support = tail_support
        self.tail_fraction = tail_fraction
        self.smooth_log_gamma = smooth_log_gamma
        self._step = 0
        self.items = []
        for lin, importance_fn in targets:
            m = _Mask(lin.weight)
            parametrize.register_parametrization(lin, "weight", m)
            self.items.append((lin, m.mask, lin.parametrizations.weight.original, importance_fn))

    @classmethod
    def from_config(cls, cfg, autoencoder, *, total_steps: int) -> "Sparsifier":
        """Build from the `cfg.sparsifier` block of `train.yaml`. The class owns
        its own config schema — the training script does not."""
        return cls(
            autoencoder.sparsify,
            support=cfg.support,
            total_steps=total_steps,
            warmup=cfg.warmup,
            finetune=cfg.finetune,
            row_floor=cfg.row_floor,
            schedule=cfg.schedule,
            tail_support=cfg.tail_support,
            tail_fraction=cfg.tail_fraction,
            smooth_log_gamma=cfg.smooth_log_gamma,
        )

    @property
    def support(self) -> float:
        """Live fraction of weights kept; 1.0 when there are no targets."""
        return self.items[0][1].float().mean().item() if self.items else 1.0

    def _keep_frac(self, t: float) -> float:
        t = min(1.0, max(0.0, t))
        if self.target_support >= 1.0:
            return 1.0
        if self.schedule == "quadratic":
            return self.target_support + (1 - self.target_support) * (1 - t) ** 2
        if self.schedule == "log":
            return math.exp(t * math.log(self.target_support))
        if self.schedule == "smooth_log":
            if self.smooth_log_gamma <= 0.0:
                raise ValueError(f"smooth_log_gamma must be positive, got {self.smooth_log_gamma}")
            return math.exp((t ** self.smooth_log_gamma) * math.log(self.target_support))
        if self.schedule == "quadratic_log_tail":
            tail_support = max(self.target_support, min(self.tail_support, 1.0))
            tail_fraction = min(max(self.tail_fraction, 0.0), 1.0)
            if tail_fraction == 0.0 or self.target_support >= tail_support:
                return self.target_support + (1 - self.target_support) * (1 - t) ** 2
            tail_start = 1.0 - tail_fraction
            if t < tail_start:
                u = t / max(tail_start, 1e-12)
                return tail_support + (1 - tail_support) * (1 - u) ** 2
            v = (t - tail_start) / max(tail_fraction, 1e-12)
            log_keep = (1 - v) * math.log(tail_support) + v * math.log(self.target_support)
            return math.exp(log_keep)
        raise ValueError(
            f"unknown sparsifier schedule {self.schedule!r}; "
            "expected 'quadratic', 'log', 'smooth_log', or 'quadratic_log_tail'"
        )

    @staticmethod
    def _mask_optimizer_state(optimizers, p: Tensor, mask: Tensor) -> None:
        for opt in optimizers:
            state = opt.state.get(p)
            if not state:
                continue
            for value in state.values():
                if isinstance(value, Tensor) and value.shape == p.shape:
                    value.mul_(mask)

    @torch.no_grad()
    def project(self, optimizers=()):
        for _, mask, w, _ in self.items:
            w.mul_(mask)
            self._mask_optimizer_state(optimizers, w, mask)

    @torch.no_grad()
    def step(self, optimizers=()):
        self._step += 1
        self.project(optimizers)
        if self._step >= self.finetune_start:
            return
        t = min(1.0, self._step / max(1, self.warmup_end))
        keep_frac = self._keep_frac(t)
        for _, mask, w, importance_fn in self.items:
            # Optimizers such as Aurora can produce dense updates from masked
            # gradients. Those entries are inactive in the forward pass, so do
            # not let their phantom magnitude influence the next top-K mask.
            score = importance_fn(w)
            k = round(w.numel() * keep_frac)
            new_mask = topk_mask(score, k)
            # Per-row floor: rows starved by global top-K get their per-row top-`row_floor`
            # forced on (prevents dead-neuron collapse). row_floor=0 makes starved empty.
            cols = new_mask.shape[1]
            floor = min(self.row_floor, cols)
            starved = (new_mask.sum(dim=1) < floor).nonzero(as_tuple=True)[0]
            if len(starved):
                top = score[starved].topk(floor, dim=1).indices
                new_mask.view(-1)[(starved[:, None] * cols + top).flatten()] = 1.0
            mask.copy_(new_mask)
        self.project(optimizers)

    def freeze(self):
        """Bake the mask into the raw weight; drop the parametrization wrapper."""
        for lin, *_ in self.items:
            parametrize.remove_parametrizations(lin, "weight", leave_parametrized=True)
