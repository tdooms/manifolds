"""``Config`` (training hyperparameters → derived dims + canonical model name) and
``Autoencoder`` (registry-aware ABC with save/load + canonicalize)."""
import json
import math
import pathlib
from abc import abstractmethod

import torch
from huggingface_hub import HfApi, hf_hub_download
from jaxtyping import Float
from safetensors.torch import load_model, save_model
from torch import Tensor, nn
from torch.nn.utils.parametrize import is_parametrized

from autoencoders.paths import WEIGHTS


class Config:
    """Hyperparameters defining an AE; derives ``d_features``/``d_composites`` and canonical ``name``."""
    def __init__(
        self,
        layer: int,                         # hooked layer index
        kind: str,                          # AE kind ("mixed", "vanilla", ...)
        d_model: int = 0,                   # hook-point dimension; 0 when only the canonical name is needed
        expansion: int = 4,                 # d_features = d_model · expansion
        bottleneck: int = 2,                # d_composites = d_model · bottleneck (Mixed/Combined only)
        hoyer: float = 0.0,                 # activation-Hoyer regulariser weight
        hoyer_w: float = 0.0,               # weight-Hoyer regulariser weight (mixed-weighted only)
        hook: str = "mlp",                  # "mlp" (post-attn residual) or "layer" (pre-block)
        version: int = 2,                   # canonical = 2
        tags: tuple[str, ...] = (),         # extra suffixes on the saved-model name
        tiles: int | None = None,           # tiled bilinear product tile count; None = ceil(d_features/4096)
        k: int | None = None,               # TopK SAE: kept features per token
        penalty: float = 0.1,               # composite-Gram participation-ratio decorrelation (Mixed/Combined)
    ):
        self.d_model = d_model
        self.layer = layer
        self.kind = kind
        self.expansion = expansion
        self.bottleneck = bottleneck
        self.hoyer = hoyer
        self.hoyer_w = hoyer_w
        self.hook = hook
        self.version = version
        self.tags = tuple(tags)
        self.tiles = tiles or math.ceil(self.d_features / 4096) or 1
        self.k = k
        self.penalty = penalty

    @property
    def d_features(self) -> int:
        return self.d_model * self.expansion

    @property
    def d_composites(self) -> int:
        return self.d_model * self.bottleneck

    @property
    def name(self):
        """Canonical save-folder name. Hoyer in 1-sig-fig scientific (``0.3 → h3e-1``)."""
        def _h(prefix: str, x: float) -> str:
            return f"{prefix}0" if x == 0 else (
                f"{prefix}{x:.0e}".replace("e-0", "e-").replace("e+0", "e").replace("e+", "e")
            )
        version = [f"v{self.version}"] if self.version > 0 else []
        bottleneck = [f"b{self.bottleneck}"] if self.kind in ("mixed", "mixed-weighted", "combined") else []
        topk = [f"k{self.k}"] if self.kind == "topk" else []
        hoyer_w = [_h("hw", self.hoyer_w)] if self.kind == "mixed-weighted" else []
        return "-".join([
            self.kind, *version,
            f"l{self.layer:02d}", f"x{self.expansion}", *bottleneck, *topk, _h("h", self.hoyer), *hoyer_w,
            *self.tags,
        ])


class Autoencoder(nn.Module):
    """Registry-aware AE base. Subclasses register via ``kind=`` + ``version=`` keyword args;
    pass ``aliases=("foo", ...)`` to register the same class under additional kinds (e.g. Mixed
    serves both ``"mixed"`` and ``"dense"``). Abstract intermediates omit ``kind`` to skip
    registration."""
    _subclasses = {}

    def __init_subclass__(cls, *, kind: str | None = None, aliases: tuple[str, ...] = (),
                          version: int = 2, **kwargs):
        super().__init_subclass__(**kwargs)
        if kind is None:
            return
        for k in (kind, *aliases):
            Autoencoder._subclasses[(k, version)] = cls

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.config = config

    @property
    def sparsify(self) -> list:
        """Linear layers exposed to the Sparsifier; empty for AEs without a D bottleneck."""
        return []

    @torch.no_grad()
    def canonicalize(self):
        """Gauge fix: ``‖L_j‖ = ‖R_j‖ = 1`` and ``⟨L_j, R_j⟩ ≥ 0``; the absorbed scale moves into D.
        Forward, loss, and B_k are invariant. No-op for AEs without a bottleneck (D).
        """
        if not self.sparsify:
            return
        [down] = self.sparsify
        left, right = self.left.weight, self.right.weight
        nl = left.norm(dim=1, keepdim=True).clamp_min(1e-30)
        nr = right.norm(dim=1, keepdim=True).clamp_min(1e-30)
        sign = (left * right).sum(-1, keepdim=True).sign()
        sign[sign == 0] = 1                                                 # exactly-orthogonal feature: keep R as-is

        left.div_(nl)
        right.div_(nr).mul_(sign)
        raw = down.parametrizations.weight.original if is_parametrized(down, "weight") else down.weight
        raw.mul_((nl * nr * sign).flatten().to(raw))

    def _like(self):
        return dict(device=next(self.parameters()).device, dtype=next(self.parameters()).dtype)

    @staticmethod
    def from_config(kind, version=2, **kwargs):
        cls = Autoencoder._subclasses[(kind, version)]
        return cls(Config(kind=kind, version=version, **kwargs))

    def save(self, base: str, push_to_hub: bool = False):
        base = base.lower().split('/')[-1]
        folder = WEIGHTS / base / self.config.name
        folder.mkdir(parents=True, exist_ok=True)

        save_model(self, folder / "model.safetensors")
        (folder / "config.json").write_text(json.dumps(vars(self.config), indent=2))

        if push_to_hub:
            HfApi().upload_folder(folder_path=folder, path_in_repo=self.config.name, repo_id=f"tdooms/{base}-scope")

    @staticmethod
    def load(base: str, kind: str, layer: int, expansion: int,
             version: int = 2, hoyer: float = 0.0, bottleneck: int = 2, tags: tuple = (), hf: bool = False):
        """Load from HF (``hf=True``) or local ``WEIGHTS/<base>/<name>/``."""
        base = base.lower().split('/')[-1]
        name = Config(kind=kind, version=version, layer=layer, expansion=expansion,
                      bottleneck=bottleneck, hoyer=hoyer, tags=tags).name

        if hf:
            config_path = hf_hub_download(repo_id=f"tdooms/{base}-scope", filename=f"{name}/config.json")
            model_path = hf_hub_download(repo_id=f"tdooms/{base}-scope", filename=f"{name}/model.safetensors")
        else:
            config_path = WEIGHTS / base / name / "config.json"
            model_path = WEIGHTS / base / name / "model.safetensors"

        config = Config(**json.loads(pathlib.Path(config_path).read_text()))
        autoencoder = Autoencoder._subclasses[(kind, version)](config)
        load_model(autoencoder, str(model_path), strict=True)
        return autoencoder

    @abstractmethod
    def loss_fn(self, x: Float[Tensor, "n d_model"], scale: Tensor): pass

    @abstractmethod
    def forward(self, x: Float[Tensor, "n d_model"]): pass

    @abstractmethod
    def network(self, mod='inp'): pass
