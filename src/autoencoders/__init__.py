from autoencoders.base import Autoencoder, Config
from autoencoders.composite import Composite
from autoencoders.paths import (
    ACTIVATIONS,
    MANIFOLDS,
    WEIGHTS,
    base_name,
    cache_path,
    composite_feather,
    composite_json,
)
from autoencoders.primitive import Primitive
from autoencoders.topk import TopK

# Side-effect import: registers the retired ``sparse-weighted`` kind so old
# checkpoints with that ``kind`` still load via ``Autoencoder.load(...)``.
from autoencoders.experimental import composite_weighted as _composite_weighted  # noqa: F401

__all__ = [
    "ACTIVATIONS", "MANIFOLDS", "WEIGHTS",
    "Autoencoder", "Config", "Composite", "Primitive", "TopK",
    "base_name", "cache_path", "composite_feather", "composite_json",
]
