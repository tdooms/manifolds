"""``Config`` (pure hyperparameter bag) and registry-aware ``Autoencoder`` base.

Each child implements:

* ``encode(x) → latent`` — the encoder math.
* ``reconstruction(latent, x) → (recon_sq, cross, target)`` — the three terms of
  ``‖recon - target‖²``, per token.
* ``network(mod)`` — quimb tensor-network view (optional).
* ``self.offset`` — learned Hoyer shift (allocated in the child's ``__init__``).

Save-folder name comes from ``Config.name`` — one rule, all kinds.
"""
import json
import os
import pathlib
from dataclasses import dataclass

import torch
from huggingface_hub import HfApi, snapshot_download
from jaxtyping import Float
from safetensors.torch import load_file, save_model
from torch import Tensor, nn

from autoencoders import WEIGHTS

# HuggingFace Hub repo id pattern. ``{base}`` is replaced with the model's base name
# (e.g. ``qwen3.5-0.8b``). Set ``BAE_HF_REPO_FMT`` to push under your own namespace.
_HF_REPO_FMT = os.environ.get("BAE_HF_REPO_FMT", "{base}-scope")


def density(x: Float[Tensor, "... n"], dim: int = -1):
    """Hoyer density: 0 = sparse (one-hot), 1 = dense (uniform)."""
    n = x.size(dim)
    return (x.norm(p=1, dim=dim) / x.norm(p=2, dim=dim).clamp_min(1e-10) - 1.0) / (n**0.5 - 1.0)


def _hoyer_tag(x: float) -> str:
    """``0 → "h0"``, ``0.3 → "h3e-1"``, ``3.0 → "h3e0"`` — single-sig-fig scientific tag
    used in save-folder names. Strips leading zero from the exponent."""
    if x == 0:
        return "h0"
    return (f"h{x:.0e}".replace("e-0", "e-").replace("e+0", "e").replace("e+", "e"))


@dataclass(kw_only=True)
class Config:
    """Pure-data hyperparameter bag. ``Config.name`` is the canonical save-folder name."""
    layer: int
    kind: str
    d_model: int
    d_latent: int
    d_hidden: int | None = None
    hoyer: float = 0.0
    hook: str = "mlp"
    tags: tuple[str, ...] = ()
    tiles: int = 4
    k: int | None = None
    penalty: float = 0.1

    def __post_init__(self):
        self.tags = tuple(self.tags)

    @property
    def name(self) -> str:
        """``{kind}-l{NN}-x{exp}[-b{bot}][-k{K}]-{hoyer}[-{tags}]``. Single rule across kinds:
        ``b{bot}`` only when there's a separate latent bottleneck (Composite/Quadratic);
        ``k{K}`` only for TopK."""
        exp = (self.d_hidden or self.d_latent) // self.d_model
        parts = [self.kind, f"l{self.layer:02d}", f"x{exp}"]
        if self.d_hidden:
            parts.append(f"b{self.d_latent // self.d_model}")
        if self.k:
            parts.append(f"k{self.k}")
        parts.append(_hoyer_tag(self.hoyer))
        parts.extend(self.tags)
        return "-".join(parts)


class Autoencoder(nn.Module):
    """Registry-aware base. Subclasses register via ``kind="..."`` in their class header."""

    _subclasses: dict[str, type] = {}

    def __init_subclass__(cls, *, kind: str, **kw):
        super().__init_subclass__(**kw)
        Autoencoder._subclasses[kind] = cls

    def __init__(self, config: Config):
        super().__init__()
        self.config = config

    @property
    def name(self) -> str:
        return self.config.name

    @property
    def sparsify(self) -> list:
        """``[(linear, mask_fn), ...]`` — Sparsifier targets paired with their mask scorers.
        Empty by default; Composite returns its ``D`` matrix paired with a gauge-invariant
        scorer."""
        return []

    def encode(self, x):
        raise NotImplementedError

    def reconstruction(self, latent, x):
        raise NotImplementedError

    def network(self, mod: str):
        """Tensor-network view of the per-latent bilinear forms ``B_k``, with the
        open composite axis labelled ``h:{mod}`` (so two networks built with distinct
        ``mod`` can be contracted side by side). Subclasses that have a TN
        representation override; TopK and friends raise."""
        raise NotImplementedError(f"no TN representation for {type(self).__name__}")

    def forward(self, x: Float[Tensor, "n d_model"]):
        assert x.dim() == 2, f"v2 AEs expect token-flat (n, d_model); got {tuple(x.shape)}"
        return self.encode(x)

    @torch.no_grad()
    def canonicalize(self):
        """No-op default: AEs without a gauge to fix (Primitive, TopK) inherit this.
        Composite overrides to normalise L/R and absorb scale into D."""

    @torch.compile(fullgraph=True)
    def loss_fn(self, x: Float[Tensor, "n d_model"], scale: Tensor):
        """``(loss, metrics)``. Metrics are unprefixed scalars (`mse`, `hoyer`); train.py
        adds the wandb namespace at the logging boundary."""
        latent = self.forward(x)
        recon_sq, cross, target = self.reconstruction(latent, x)
        mse = ((recon_sq - 2 * cross + target) / target.clamp_min(1e-6)).mean()
        d = density(latent + self.offset, dim=0)
        reg = scale * self.config.hoyer * d.pow(2).mean()
        return mse + reg, {"mse": mse, "hoyer": d.mean()}

    @staticmethod
    def from_config(kind: str, **kw):
        return Autoencoder._subclasses[kind](Config(kind=kind, **kw))

    @staticmethod
    def from_path(path: pathlib.Path | str) -> "Autoencoder":
        """Load an AE from any weights folder (config.json + model.safetensors)."""
        path = pathlib.Path(path)
        ae = Autoencoder.from_config(**json.loads((path / "config.json").read_text()))
        ae.load_state_dict(load_file(str(path / "model.safetensors")), strict=True)
        return ae

    def save(self, base: str) -> pathlib.Path:
        """Write ``WEIGHTS / <base> / <name> / {config.json, model.safetensors}``.
        Returns the folder path so callers can chain (``promote``, ``push``)."""
        base = base.lower().split("/")[-1]
        folder = WEIGHTS / base / self.config.name
        folder.mkdir(parents=True, exist_ok=True)
        save_model(self, folder / "model.safetensors")
        (folder / "config.json").write_text(json.dumps(vars(self.config), indent=2))
        return folder

    def push(self, base: str) -> None:
        """Upload the saved folder to ``BAE_HF_REPO_FMT.format(base=...)``. Caller saved first."""
        base = base.lower().split("/")[-1]
        HfApi().upload_folder(folder_path=WEIGHTS / base / self.config.name,
                              path_in_repo=self.config.name,
                              repo_id=_HF_REPO_FMT.format(base=base))

    @staticmethod
    def load(base: str, kind: str, *, hf: bool = False, **config_kw) -> "Autoencoder":
        """Load via the canonical save-folder name. Caller passes the Config kwargs they
        used to train; ``Config.name`` builds the folder name."""
        base = base.lower().split("/")[-1]
        name = Config(kind=kind, **config_kw).name
        if hf:
            folder = pathlib.Path(snapshot_download(repo_id=_HF_REPO_FMT.format(base=base),
                                                   allow_patterns=[f"{name}/*"])) / name
        else:
            folder = WEIGHTS / base / name
        return Autoencoder.from_path(folder)


