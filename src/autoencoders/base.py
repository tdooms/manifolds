import torch
import os
import json
import shutil
import math

from torch import nn
from abc import abstractmethod

from safetensors.torch import load_model, save_model
from huggingface_hub import hf_hub_download, HfApi
from jaxtyping import Float
from torch import Tensor
from typing import List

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
        tags: List[str] | None = None,      # Tags to identify the model
        tiles: int | None = None,           # Number of tiles for tensor products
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
        return '-'.join([self.kind, *version, f"l{self.layer:02d}", f"x{self.expansion}", *bottleneck, f"h{int(self.hoyer*100)}", *self.tags])
    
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
        self.register_buffer("mu", torch.zeros(config.d_model))                  # activation centroid; populated from cache manifest at training time

    def preprocess(self, x):
        """Common pre-bilinear-map step. Single source of truth for `forward` and analysis tools."""
        return x - self.mu

    def _like(self):
        return dict(device=next(self.parameters()).device, dtype=next(self.parameters()).dtype)
    
    @staticmethod
    def from_config(kind, version=2, **kwargs):
        return Autoencoder._subclasses[(kind, version)].from_config(**kwargs)
    
    def save(self, base: str, root: str = "_weights", push_to_hub: bool = False, delete_local: bool = False):
        base = base.lower().split('/')[-1]
        folder = f"{root}/{base}/{self.config.name}"
        os.makedirs(folder, exist_ok=True)
        
        save_model(self, f"{folder}/model.safetensors")
        json.dump(vars(self.config), open(f'{folder}/config.json', 'w'), indent=2)
        
        if push_to_hub:
            repo_id = f"tdooms/{base}-scope"
            HfApi().upload_folder(folder_path=folder, path_in_repo=self.config.name, repo_id=repo_id)
        
        if delete_local:
            shutil.rmtree(folder)

    @staticmethod
    def load(base: str, kind: str, layer: int, expansion: int, version: int = 2, hoyer: float = 0.0, bottleneck: int = 2, tags=[], hf=False):
        """Load an autoencoder from HuggingFace ``hf = True`` or local storage ``hf = False``."""
        base = base.lower().split('/')[-1]
        name = Config(kind=kind, version=version, layer=layer, expansion=expansion, bottleneck=bottleneck, hoyer=hoyer, tags=tags, d_model=0).name
        
        if hf:
            config_path = hf_hub_download(repo_id=f"tdooms/{base}-scope", filename=f"{name}/config.json")
            model_path = hf_hub_download(repo_id=f"tdooms/{base}-scope", filename=f"{name}/model.safetensors")
        else:
            config_path = f"_weights/{base.lower()}/{name}/config.json"
            model_path = f"_weights/{base.lower()}/{name}/model.safetensors"

        config = Config(**json.load(open(config_path)))
        autoencoder = Autoencoder._subclasses[(kind, version)](config)
        
        # Load weights with strict=False to handle dtype mismatches
        load_model(autoencoder, model_path, strict=False)
        return autoencoder

    @abstractmethod
    def loss_fn(self, x: Float[Tensor, "... acts"], mask: Float[Tensor, "..."], step: Tensor): pass

    @abstractmethod
    def forward(self, x: Float[Tensor, "... acts"]): pass

    @abstractmethod
    def network(self, mod='inp'): pass