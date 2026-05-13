"""Dataset-agnostic training loop for any :class:`Autoencoder`.

``train_loop`` is the inner loop: Muon for 2-D weights, AdamW for 1-D scalars, optional
sparsifier mask scheduling, optional wandb logging. The source is any iterable yielding
``(n, d_model)`` tensors — a torch ``DataLoader``, an ``Activations`` generator, or
``batches_from(x, batch_size)`` over a flat tensor. No dataset assumptions; the LM CLI
wires its own source and calls this.

Tutorials:

    train_loop(ae, batches_from(x, batch_size=256), steps=500)

LM CLI (``cli/train.py``):

    train_loop(ae, (acts for acts, *_ in cache), steps=cfg.steps, ...)
"""
from collections.abc import Iterable, Iterator

import torch
from torch import Tensor
from torch.optim import Muon
from tqdm import tqdm

from autoencoders.base import Autoencoder
from autoencoders.utils.sparsifier import Sparsifier


def batches_from(x: Tensor, batch_size: int, *, seed: int = 0) -> Iterator[Tensor]:
    """Infinitely yield shuffled ``(batch_size, d)`` chunks from flat ``(n, d)`` tensor
    ``x``. Caller bounds via ``train_loop(..., steps=N)``."""
    g = torch.Generator().manual_seed(seed)
    while True:
        perm = torch.randperm(x.shape[0], generator=g)
        for i in range(0, x.shape[0] - batch_size + 1, batch_size):
            yield x[perm[i:i + batch_size]]


def train_loop(
    ae: Autoencoder,
    source: Iterable[Tensor],
    *,
    steps: int,
    warmup_steps: int = 64,
    muon_lr: float = 0.03,
    sparsifier: Sparsifier | None = None,
    run = None,
) -> None:
    """Train ``ae`` for ``steps`` optimiser steps on batches from ``source``.

    ``source`` must yield ``(b, d_model)`` tensors per step (already device-side or
    transferable). For a flat tensor, wrap with ``batches_from(x, batch_size)``.
    """
    params = list(ae.parameters())
    weights = [p for p in params if p.dim() == 2]
    scalars = [p for p in params if p.dim() != 2]
    optimizers = [Muon(weights, lr=muon_lr, weight_decay=0)]
    if scalars:
        optimizers.append(torch.optim.AdamW(scalars, lr=muon_lr, weight_decay=0))

    device = next(ae.parameters()).device
    # 0-dim tensor; reused in-place so torch.compile doesn't re-specialize on the scalar.
    scale = torch.zeros((), device=device)

    progress = tqdm(zip(range(steps), source), total=steps)
    for step, batch in progress:
        acts = batch.to(device, non_blocking=True)
        scale.fill_(min(1.0, step / max(1, warmup_steps)))

        loss, metrics = ae.loss_fn(acts, scale)
        assert torch.isfinite(loss), f"step {step}: non-finite loss = {loss.item()}"

        for opt in optimizers:
            opt.zero_grad()
        loss.backward()

        progress.set_description(
            f"loss = {loss:.5f} | mse = {metrics['mse']:.5f}"
            + (f" | nnz = {sparsifier.nnz:.3f}" if sparsifier else "")
        )
        if run:
            run.log({f"train/{k}": v for k, v in metrics.items()} | {
                "train/loss":          loss.item(),
                "train/scale":         scale.item(),
                "train/learning_rate": optimizers[0].param_groups[0]["lr"],
                "train/grad_norm":     torch.nn.utils.get_total_norm([p.grad for p in params]).item(),
                "train/weight_norm":   torch.nn.utils.get_total_norm([p.data for p in params]).item(),
            } | ({"train/nnz": sparsifier.nnz} if sparsifier else {}),
            step=step, commit=True)

        for opt in optimizers:
            opt.step()
        if sparsifier:
            sparsifier.step()

    if sparsifier:
        sparsifier.freeze()
