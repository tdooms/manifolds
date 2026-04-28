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
    def __init__(
        self,
        d_model: int,                       # Model dimension at the hook point
        expansion: int | None = 4,          # Expansion factor for the autoencoder
        bottleneck: int | None = 2,         # Bottleneck expansion factor for the Mixed autoencoders
        d_features: int | None = None,      # Direct feature count (overrides expansion)
        d_composites: int | None = None,    # Direct bottleneck dim (overrides bottleneck multiplier)
        hoyer: float = 0.0,                 # Weight on the activation Hoyer-density penalty
        layer: int | None = None,           # Layer to hook the model at
        hook_target: str = "mlp",           # Sub-module of the layer to hook ("mlp" or "layer")
        kind: str = "undefined",            # The autoencoder kind (e.g., "vanilla", "ordered", etc.)
        version: int = 2,                   # The autoencoder version (v2 is canonical; v0/v1 retired)
        tags: list[str] | None = None,      # Tags to identify the model
        tiles: int | None = None,           # Number of tiles for tensor products
        k: int | None = None,               # TopK SAE: features kept per token
        **kwargs                            # Absorbs any extra arguments
    ):

        self.d_model = d_model
        self.expansion = expansion
        self.bottleneck = bottleneck
        self.hoyer = hoyer
        self.layer = layer
        self.hook_target = hook_target
        self.kind = kind
        self.version = version
        self.tags = tags or []
        self._d_features = d_features
        self._d_composites = d_composites
        self.tiles = tiles or math.ceil(self.d_features / 4096)
        self.k = k
        self.kwargs = kwargs

    @property
    def d_features(self) -> int:
        return self._d_features or int(self.d_model * self.expansion)

    @property
    def d_composites(self) -> int:
        return self._d_composites or int(self.d_model * self.bottleneck)

    @property
    def name(self):
        version = [f"v{self.version}"] if self.version > 0 else []
        bottleneck = [f"b{self.bottleneck}"] if self.kind in ("mixed", "combined") else []
        topk = [f"k{self.k}"] if self.kind == "topk" else []
        return "-".join([
            self.kind, *version,
            f"l{self.layer:02d}", f"x{self.expansion}", *bottleneck, *topk, f"h{int(self.hoyer*100)}",
            *self.tags,
        ])

    def __str__(self):
        return self.__dict__.__str__()

class Autoencoder(nn.Module):
    """A sparse tensor network autoencoder class."""
    _subclasses = {}

    def __init_subclass__(cls, kind=None, version=None, **kwargs):
        super().__init_subclass__(**kwargs)

        if kind is None or version is None:
            raise ValueError("Subclasses must declare a model 'kind' and 'version' attribute.")

        Autoencoder._subclasses[(kind, version)] = cls

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.config = config
        # activation centroid; populated from cache manifest at training time
        self.register_buffer("mu", torch.zeros(config.d_model))

    def preprocess(self, x):
        """Common pre-bilinear-map step. Single source of truth for `forward` and analysis tools."""
        return x - self.mu

    @property
    def sparsify(self) -> list:
        """Linear layers the sparsifier should manage. Empty when the AE has no bottleneck."""
        return []

    @torch.no_grad()
    def canonicalize(self):
        """Push per-feature L/R row norms into D's columns; pin sign so ⟨L̂_j, R̂_j⟩ ≥ 0.

        Pure gauge transformation — preserves forward, loss, and form B_k. After this call
        ``‖L_j‖ = ‖R_j‖ = 1`` for all j, and D's columns carry the canonical scale (= D̃ in
        the analysis). Mutates ``down.original`` if the sparsifier has parametrised
        ``down.weight``. No-op for AEs without a bottleneck.
        """
        if not self.sparsify:
            return
        [down] = self.sparsify
        sl = self.left.weight.norm(dim=1, keepdim=True).clamp_min(1e-30)
        sr = self.right.weight.norm(dim=1, keepdim=True).clamp_min(1e-30)
        self.left.weight.div_(sl)
        self.right.weight.div_(sr)
        s = (sl * sr).squeeze()
        weight = down.parametrizations.weight.original if is_parametrized(down, "weight") else down.weight
        weight.mul_(s.to(weight))

        sign = (self.left.weight * self.right.weight).sum(-1).sign()
        sign[sign == 0] = 1                                                         # untouched if exactly orthogonal
        self.right.weight.mul_(sign.unsqueeze(-1))
        weight.mul_(sign.to(weight))

    def _like(self):
        return dict(device=next(self.parameters()).device, dtype=next(self.parameters()).dtype)

    @staticmethod
    def from_config(kind, version=2, **kwargs):
        return Autoencoder._subclasses[(kind, version)].from_config(**kwargs)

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
        """Load an autoencoder from HuggingFace ``hf = True`` or local storage ``hf = False``."""
        base = base.lower().split('/')[-1]
        name = Config(kind=kind, version=version, layer=layer, expansion=expansion,
                      bottleneck=bottleneck, hoyer=hoyer, tags=list(tags), d_model=0).name

        if hf:
            config_path = hf_hub_download(repo_id=f"tdooms/{base}-scope", filename=f"{name}/config.json")
            model_path = hf_hub_download(repo_id=f"tdooms/{base}-scope", filename=f"{name}/model.safetensors")
        else:
            config_path = WEIGHTS / base / name / "config.json"
            model_path = WEIGHTS / base / name / "model.safetensors"

        config = Config(**json.loads(pathlib.Path(config_path).read_text()))
        autoencoder = Autoencoder._subclasses[(kind, version)](config)

        load_model(autoencoder, str(model_path), strict=False)
        return autoencoder

    @abstractmethod
    def loss_fn(self, x: Float[Tensor, "... acts"], mask: Float[Tensor, "..."], step: Tensor): pass

    @abstractmethod
    def forward(self, x: Float[Tensor, "... acts"]): pass

    @abstractmethod
    def network(self, mod='inp'): pass
