"""``Config`` (pure hyperparameter bag) and registry-aware ``Autoencoder`` base.

Each child implements:

* ``encode(x) → latent`` — the encoder math (one self-contained method per file).
* ``reconstruction(latent, x) → (recon_sq, cross, target)`` — the three terms of
  ``‖recon - target‖²``, per token. Bilinear AEs return latent-only ``recon_sq``/``cross``
  with ``target = ‖x‖⁴``; TopK returns ``(‖dec(h)‖², ⟨dec(h), x⟩, ‖x‖²)``.
* ``network(mod)`` — the quimb tensor-network view (optional).
* ``name`` — the canonical save-folder name (kind-specific).
* ``self.offset`` — the learned Hoyer shift (allocated in the child's ``__init__`` because
  its dim is per-AE).

The parent owns ``forward`` (asserts the rank-2 token-flat shape, dispatches to
``encode``) and the loss assembly (NMSE from the triple + Hoyer regulariser).
``canonicalize`` is per-child — only AEs with a gauge to fix (Composite) define it.
"""
import json
import math
import pathlib

import torch
from huggingface_hub import HfApi, hf_hub_download
from jaxtyping import Float
from safetensors.torch import load_file, save_model
from torch import Tensor, nn

from autoencoders.paths import WEIGHTS


def density(x: Float[Tensor, "... n"], dim: int = -1):
    """Hoyer density: 0 = sparse (one-hot), 1 = dense (uniform)."""
    n = x.size(dim)
    return (x.norm(p=1, dim=dim) / x.norm(p=2, dim=dim).clamp_min(1e-10) - 1.0) / (n**0.5 - 1.0)


def auto_tiles(bilinear_dim: int, budget: int = 4096) -> int:
    """Smallest divisor of ``bilinear_dim`` that keeps each tile ≤ ``budget`` wide.
    Tile-pair einsum needs the dim cleanly divisible; the budget caps peak memory."""
    lo = max(math.ceil(bilinear_dim / budget), 1)
    return next(d for d in range(lo, bilinear_dim + 1) if bilinear_dim % d == 0)


def format_hoyer(x: float) -> str:
    """``0.3 → h3e-1``, ``0 → h0`` — 1-sig-fig scientific."""
    if x == 0:
        return "h0"
    return f"h{x:.0e}".replace("e-0", "e-").replace("e+0", "e").replace("e+", "e")


class Config:
    """Pure-data hyperparameter bag — no derived properties, no kind dispatch."""

    def __init__(
        self,
        *,
        layer: int,
        kind: str,
        d_model: int,
        d_latent: int,
        d_hidden: int | None = None,
        hoyer: float = 0.0,
        hook: str = "mlp",
        tags: tuple[str, ...] = (),
        tiles: int | None = None,
        k: int | None = None,
        penalty: float = 0.1,
    ):
        self.layer = layer
        self.kind = kind
        self.d_model = d_model
        self.d_hidden = d_hidden
        self.d_latent = d_latent
        self.hoyer = hoyer
        self.hook = hook
        self.tags = tuple(tags)
        self.k = k
        self.penalty = penalty
        # User override only — each AE class derives its own default in ``__init__``
        # because the bilinear-feature dim depends on the AE (Composite uses d_hidden,
        # Primitive uses d_latent). The tile-pair einsum requires that dim divisible by tiles.
        self.tiles = tiles


class Autoencoder(nn.Module):
    """Registry-aware base. Subclasses register via ``kind=`` (and optional ``aliases=``)."""

    _subclasses: dict[str, type] = {}

    def __init_subclass__(cls, *, kind: str, aliases: tuple[str, ...] = (), **kw):
        super().__init_subclass__(**kw)
        for k in (kind, *aliases):
            Autoencoder._subclasses[k] = cls

    def __init__(self, config: Config):
        super().__init__()
        self.config = config

    @property
    def name(self) -> str:
        """Canonical save-folder name. Override in subclass."""
        raise NotImplementedError

    @property
    def sparsify(self) -> list:
        """``nn.Linear`` layers exposed to the Sparsifier; empty by default."""
        return []

    def encode(self, x):
        raise NotImplementedError

    def reconstruction(self, latent, x):
        raise NotImplementedError

    def network(self, mod: str):
        raise NotImplementedError

    def forward(self, x: Float[Tensor, "n d_model"]):
        assert x.dim() == 2, f"v2 AEs expect token-flat (n, d_model); got {tuple(x.shape)}"
        return self.encode(x)

    @torch.no_grad()
    def canonicalize(self):
        """No-op default: AEs without a gauge to fix (Primitive, TopK) inherit this.
        Composite overrides to normalise L/R and absorb scale into D."""

    @torch.compile(fullgraph=True)
    def loss_fn(self, x: Float[Tensor, "n d_model"], scale: Tensor):
        latent = self.forward(x)
        recon_sq, cross, target = self.reconstruction(latent, x)
        error = ((recon_sq - 2 * cross + target) / target.clamp_min(1e-6)).mean()

        d = density(latent + self.offset, dim=0)
        reg = scale * self.config.hoyer * d.pow(2).mean()
        return error + reg, {"train/mse": error, "train/hoyer": d.mean()}

    def _like(self):
        p = next(self.parameters())
        return dict(device=p.device, dtype=p.dtype)

    @staticmethod
    def from_config(kind: str, **kw):
        return Autoencoder._subclasses[kind](Config(kind=kind, **kw))

    @staticmethod
    def from_path(path: pathlib.Path | str) -> "Autoencoder":
        """Load an AE from any weights folder (config.json + model.safetensors).
        Sibling of :meth:`load` for callers that already have a folder path."""
        path = pathlib.Path(path)
        ae = Autoencoder.from_config(**json.loads((path / "config.json").read_text()))
        ae.load_state_dict(load_file(str(path / "model.safetensors")), strict=True)
        return ae

    def save(self, base: str, push_to_hub: bool = False):
        base = base.lower().split("/")[-1]
        folder = WEIGHTS / base / self.name
        folder.mkdir(parents=True, exist_ok=True)

        save_model(self, folder / "model.safetensors")
        (folder / "config.json").write_text(json.dumps(vars(self.config), indent=2))

        if push_to_hub:
            HfApi().upload_folder(
                folder_path=folder,
                path_in_repo=self.name,
                repo_id=f"tdooms/{base}-scope",
            )

    @staticmethod
    def load(base: str, kind: str, *, hf: bool = False, **config_kw):
        """Load via the canonical save-folder name. Caller passes the same Config kwargs they
        used to train; the AE class's ``format_name`` builds the folder name."""
        base = base.lower().split("/")[-1]
        cls = Autoencoder._subclasses[kind]
        name = cls.format_name(Config(kind=kind, **config_kw))
        if hf:
            cfg_path = hf_hub_download(repo_id=f"tdooms/{base}-scope", filename=f"{name}/config.json")
            mdl_path = hf_hub_download(repo_id=f"tdooms/{base}-scope", filename=f"{name}/model.safetensors")
        else:
            folder = WEIGHTS / base / name
            cfg_path = folder / "config.json"
            mdl_path = folder / "model.safetensors"

        config = Config(**json.loads(pathlib.Path(cfg_path).read_text()))
        ae = cls(config)
        ae.load_state_dict(load_file(str(mdl_path)), strict=True)            # dtype-tolerant — bf16 ↔ fp32
        return ae
