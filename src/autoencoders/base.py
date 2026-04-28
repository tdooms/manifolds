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
        layer: int,                         # Layer hooked
        kind: str,                          # AE kind (e.g. "mixed", "vanilla")
        expansion: int = 4,                 # d_features = d_model * expansion
        bottleneck: int = 2,                # d_composites = d_model * bottleneck (Mixed/Combined only)
        hoyer: float = 0.0,                 # Weight on the Hoyer regulariser
        hook_target: str = "mlp",           # Sub-module hooked ("mlp" or "layer")
        version: int = 2,                   # AE version (v2 is canonical)
        tags: tuple[str, ...] = (),         # Tags appended to the saved-model name
        tiles: int | None = None,           # Tile count for tiled bilinear products; None = ceil(d_features/4096)
        k: int | None = None,               # TopK SAE: features kept per token
    ):
        self.d_model = d_model
        self.layer = layer
        self.kind = kind
        self.expansion = expansion
        self.bottleneck = bottleneck
        self.hoyer = hoyer
        self.hook_target = hook_target
        self.version = version
        self.tags = tuple(tags)
        self.tiles = tiles if tiles is not None else math.ceil(self.d_features / 4096)
        self.k = k

    @property
    def d_features(self) -> int:
        return self.d_model * self.expansion

    @property
    def d_composites(self) -> int:
        return self.d_model * self.bottleneck

    @property
    def name(self):
        # Hoyer suffix uses a 4-significant-figure repr so coefficient sweeps don't collide on
        # the saved-folder name (0.001 ≠ 0.005 ≠ 0.01 — a previous int(*100) collapsed all three).
        version = [f"v{self.version}"] if self.version > 0 else []
        bottleneck = [f"b{self.bottleneck}"] if self.kind in ("mixed", "combined") else []
        topk = [f"k{self.k}"] if self.kind == "topk" else []
        hoyer = f"h{self.hoyer:g}".replace(".", "p")                        # e.g. 0.001 → "h0p001"
        return "-".join([
            self.kind, *version,
            f"l{self.layer:02d}", f"x{self.expansion}", *bottleneck, *topk, hoyer,
            *self.tags,
        ])

    def __str__(self):
        return self.__dict__.__str__()

class Autoencoder(nn.Module):
    """A sparse tensor network autoencoder class."""
    _subclasses = {}

    def __init_subclass__(cls, *, kind: str, version: int, **kwargs):
        super().__init_subclass__(**kwargs)
        Autoencoder._subclasses[(kind, version)] = cls

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.config = config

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

        # ``strict=False`` lets old checkpoints load when the AE class has gained parameters
        # (e.g. ``offset`` was added to Mixed mid-project). New params keep their init values.
        # We surface missing/unexpected keys so silent shape-mismatches are visible.
        missing, unexpected = load_model(autoencoder, str(model_path), strict=False)
        if missing or unexpected:
            print(f"[Autoencoder.load] {name}: missing={missing} unexpected={unexpected}", flush=True)
        return autoencoder

    @abstractmethod
    def loss_fn(self, x: Float[Tensor, "n d_model"], scale: Tensor): pass

    @abstractmethod
    def forward(self, x: Float[Tensor, "n d_model"]): pass

    @abstractmethod
    def network(self, mod='inp'): pass
