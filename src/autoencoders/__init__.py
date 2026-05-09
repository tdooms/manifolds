"""Autoencoder package — public API.

* :class:`Autoencoder` — registry-aware base; subclasses register via ``kind="..."``.
* :class:`Composite` (kind=``"composite"``) — bilinear ``D`` with sparsifier on at train time.
* :class:`Quadratic` (kind=``"quadratic"``) — Composite with sparsifier off; full ``D``.
* :class:`Primitive` (kind=``"atomic"``) — bilinear product *is* the latent, no ``D``.
* :class:`TopK` (kind=``"topk"``) — top-k vector-recon baseline SAE.
* :class:`Config` — pure data hyperparameter bag; ``Config.name`` is the canonical save name.

Anchor constants for the three on-disk stages: :data:`WEIGHTS`, :data:`ACTIVATIONS`,
:data:`MANIFOLDS`. Each stage's writer owns its filename schema — inline an f-string
at the call site, don't wrap.
"""
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]                          # src/autoencoders/__init__.py → repo root
WEIGHTS = ROOT / "_weights"
ACTIVATIONS = ROOT / "_activations"
MANIFOLDS = ROOT / "artifacts" / "manifolds"

# Subclass imports go after the constants so ``base.py`` can import the constants from us.
from autoencoders.base import Autoencoder, Config  # noqa: E402
from autoencoders.composite import Composite, Quadratic  # noqa: E402
from autoencoders.primitive import Primitive  # noqa: E402
from autoencoders.topk import TopK  # noqa: E402

__all__ = [
    "ACTIVATIONS",
    "MANIFOLDS",
    "WEIGHTS",
    "Autoencoder",
    "Composite",
    "Config",
    "Primitive",
    "Quadratic",
    "TopK",
]
