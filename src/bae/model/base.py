"""``Config`` (arch + training hyperparameters) and registry-aware ``Autoencoder`` base.

Each child implements:

* ``encode(x) → latent`` — the encoder math.
* ``reconstruction(latent, x) → (recon_sq, cross, target)`` — the three terms of
  ``‖recon - target‖²``, per token.

Bilinear kinds (Primitive, Composite) additionally expose ``self.left`` /
``self.right`` and an optional ``self.composition``; cross-AE Frobenius inner
products of their bilinear forms are computed by :func:`bae.analysis.metrics.cross_gram`
— not a member method.

Save-folder name comes from ``Config.name``. Provenance (model_name, layer, hook)
lives in a sibling ``source.json``, not in ``Config``.
"""
from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import torch
from jaxtyping import Float
from safetensors.torch import load_file, save_model
from torch import Tensor, nn
from tqdm import tqdm

if TYPE_CHECKING:
    from bae.data import Activations
    from bae.train import Sparsifier


def density(x: Float[Tensor, "... n"], dim: int = -1) -> Tensor:
    """0 = sparse (one-hot), 1 = dense (uniform). Mathematically in [0, 1] (Cauchy–
    Schwarz: ``‖x‖_1/‖x‖_2 ≤ √n``), but bf16 rounding in ``‖x‖_2`` can push the
    computed value a fraction above ``1.0`` for near-uniform inputs — see notes.

    Not decorated with ``@beartype``: this is called from ``loss_fn`` which is
    compiled by ``torch.compile`` at the training-step level (see
    :meth:`Autoencoder.fit`), and Dynamo can't trace through beartype's
    decorator. The jaxtyping annotation is documentation, not runtime-enforced.
    """
    n = x.size(dim)
    return (x.norm(p=1, dim=dim) / x.norm(p=2, dim=dim).clamp_min(1e-10) - 1.0) / (n**0.5 - 1.0)


@dataclass(kw_only=True)
class Config:
    """Architecture + training hyperparameters. Dataset-agnostic — provenance
    (LM layer/hook, dataset name) lives in a sibling ``source.json`` in the
    save folder, never in ``Config``. ``Config.name`` is the canonical save-folder name."""
    kind: str
    d_model: int
    d_latent: int
    d_hidden: int | None = None
    alpha: float = 0.0          # weight on the density penalty
    tags: tuple[str, ...] = ()
    k: int | None = None        # Baseline only: features kept per token

    def __post_init__(self):
        self.tags = tuple(self.tags)

    @property
    def name(self) -> str:
        """``{kind}-x{exp}[-k{K}][-{tags}]`` where ``exp = d_latent // d_model``.
        ``k{K}`` only for Baseline. ``d_hidden`` and ``alpha`` aren't in the name —
        the canonical recipe pins them, and one-off variations live under ``tags``."""
        parts = [self.kind, f"x{self.d_latent // self.d_model}"]
        if self.k:
            parts.append(f"k{self.k}")
        parts.extend(self.tags)
        return "-".join(parts)


class Autoencoder(nn.Module):
    """Registry-aware base. Subclasses register via ``kind="..."`` in their class header."""

    _subclasses: ClassVar[dict[str, type]] = {}

    def __init_subclass__(cls, *, kind: str, **kw):
        super().__init_subclass__(**kw)
        Autoencoder._subclasses[kind] = cls

    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self.composition: nn.Linear | None = None                           # bilinear kinds override in their __init__

    @property
    def name(self) -> str:
        return self.config.name

    @property
    def sparsify(self) -> list:
        """``[(linear, importance_fn), ...]`` — Sparsifier targets paired with per-entry
        importance scorers. Empty by default; Composite returns its composition matrix
        paired with the gauge-invariant ``importance`` scorer."""
        return []

    def encode(self, x):
        raise NotImplementedError

    def reconstruction(self, latent, x):
        raise NotImplementedError

    def forward(self, x: Float[Tensor, "n d_model"]):
        assert x.dim() == 2, f"expected token-flat (n, d_model); got {tuple(x.shape)}"
        return self.encode(x)

    def loss_fn(self, x: Float[Tensor, "n d_model"]):
        """``(loss, metrics)``. Inputs are L2-unit-normalised so the product-space loss
        ``‖recon - xxᵀ‖²_F / ‖xxᵀ‖²_F`` reduces to ``recon_sq - 2·cross + target`` with
        ``target = ‖x‖⁴ = 1`` per sample.

        Density is computed on the per-latent batch-centred values: the per-batch mean
        is the maximum-likelihood bias to subtract for the symmetric density formula,
        so the metric measures the *shape* of each latent's firing distribution and is
        translation-invariant by construction."""
        x = x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        latent = self.forward(x)
        recon_sq, cross, target = self.reconstruction(latent, x)
        mse = (recon_sq - 2 * cross + target).mean()
        d = density(latent - latent.mean(dim=0, keepdim=True), dim=0)
        reg = self.config.alpha * d.pow(2).mean()
        return mse + reg, {"mse": mse, "density": d.mean()}

    def fit(self, cache: Activations, optimizers: list[torch.optim.Optimizer],
            sparsifier: Sparsifier, steps: int, wandb_run=None) -> int:
        """Fit for ``steps`` optimisation steps; return the number actually taken.

        Compiles zero-grad + forward + backward once; ``opt.step()`` stays outside the
        compiled region because Aurora's ``@torch.no_grad`` polar would graph-break in Dynamo.
        Batches are moved to the model's parameter device — call ``ae.to(device)`` before ``fit``."""
        device = next(self.parameters()).device

        @torch.compile
        def step(acts: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
            for opt in optimizers:
                opt.zero_grad(set_to_none=True)
            loss, metrics = self.loss_fn(acts)
            loss.backward()
            return loss, metrics

        taken = 0
        for i, (acts, *_) in tqdm(zip(range(steps), cache, strict=False), total=steps):
            sparsifier.step(optimizers)
            loss, metrics = step(acts.to(device))
            for opt in optimizers:
                opt.step()
            sparsifier.project(optimizers)
            if wandb_run is not None:
                wandb_run.log(
                    {"train/loss": loss.detach(), "train/support": sparsifier.support,
                     **{f"train/{k}": v.detach() for k, v in metrics.items()}},
                    step=i,
                )
            taken += 1
        if taken == 0:
            raise RuntimeError("training produced no batches")
        sparsifier.freeze()
        return taken

    @staticmethod
    def from_config(kind: str, **kw):
        return Autoencoder._subclasses[kind](Config(kind=kind, **kw))

    @staticmethod
    def from_path(folder: pathlib.Path | str) -> Autoencoder:
        """Load from a folder containing ``config.json`` + ``model.safetensors``."""
        folder = pathlib.Path(folder)
        ae = Autoencoder.from_config(**json.loads((folder / "config.json").read_text()))
        ae.load_state_dict(load_file(str(folder / "model.safetensors")), strict=True)
        return ae

    def save(self, folder: pathlib.Path) -> pathlib.Path:
        """Write ``config.json`` + ``model.safetensors`` into ``folder``."""
        folder.mkdir(parents=True, exist_ok=True)
        save_model(self, folder / "model.safetensors")
        (folder / "config.json").write_text(json.dumps(vars(self.config), indent=2))
        return folder
