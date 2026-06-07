"""The compiled train-step loop, lifted out of ``cli/train.py`` so it's reusable
and testable independently of Hydra config wiring.

``cli/train.py`` builds the model / optimizers / sparsifier / wandb run and calls
:func:`fit`; this module owns only the hot loop (compile once, step, log).
"""
import torch
from torch import Tensor
from tqdm import tqdm

from bae.data import Activations
from bae.model import Autoencoder
from bae.train.sparsifier import Sparsifier


def fit(autoencoder: Autoencoder, cache: Activations, optimizers: list[torch.optim.Optimizer],
        sparsifier: Sparsifier, steps: int, wandb_run=None) -> int:
    """Fit ``autoencoder`` for ``steps`` optimisation steps; return the number actually taken.

    Compiles the zero-grad + forward + backward once; ``opt.step()`` stays outside the
    compiled region because Aurora's ``@torch.no_grad`` polar would graph-break in Dynamo.
    """
    @torch.compile
    def train_step(acts: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
        loss, metrics = autoencoder.loss_fn(acts)
        loss.backward()
        return loss, metrics

    steps_taken = 0
    for step, (acts, *_) in tqdm(zip(range(steps), cache, strict=False), total=steps):
        sparsifier.step(optimizers)
        loss, metrics = train_step(acts.cuda())
        for opt in optimizers:
            opt.step()
        sparsifier.project(optimizers)
        if wandb_run is not None:
            wandb_run.log(
                {"train/loss": loss.detach(), "train/support": sparsifier.support,
                 **{f"train/{k}": v.detach() for k, v in metrics.items()}},
                step=step,
            )
        steps_taken += 1

    if steps_taken == 0:
        raise RuntimeError("training produced no batches")
    sparsifier.freeze()
    return steps_taken
