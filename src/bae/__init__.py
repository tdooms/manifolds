"""``bae`` — bilinear autoencoders. Public library surface.

* :class:`Autoencoder` — registry-aware base; subclasses register via ``kind="..."``.
* :class:`Composite` (kind=``"composite"``) — composition matrix ``C`` with sparsifier on at train time.
* :class:`Quadratic` (kind=``"quadratic"``) — Composite with sparsifier off; full ``C``.
* :class:`Primitive` (kind=``"atomic"``) — bilinear product *is* the latent, no ``C``.
* :class:`Baseline` (kind=``"baseline"``) — linear top-k SAE baseline (vector reconstruction).
* :class:`Config` — pure data hyperparameter bag; ``Config.name`` is the canonical save name.

Path anchors for the paper-companion CLI:
:data:`DATA` (raw activations & logs), :data:`ARTIFACTS` (curated weights, manifolds, figures).
A general user with their own ``(N, d)`` tensor doesn't need these.
"""
import pathlib

import torch

# Load-bearing global side effect on import. Composite/Primitive ``reconstruction``
# is a 6-tensor tile-pair einsum; the default left-to-right contraction path
# materialises a ~256 GB intermediate at d_hidden=16384 and OOMs immediately in
# eager mode. ``auto-hq`` makes ``torch.einsum`` call into ``opt_einsum``'s
# high-quality path finder once per shape signature (cached), picking an order that
# never instantiates the giant tensor. Under ``@torch.compile`` Inductor uses its
# own path optimiser and this setting is moot, but every eager call (tests, probes,
# notebooks, any library user with their own training loop) needs it.
torch.backends.opt_einsum.strategy = "auto-hq"

ROOT = pathlib.Path(__file__).resolve().parents[2]                          # src/bae/__init__.py → repo root
DATA = ROOT / "data"                                                        # raw (activations, logs)
ARTIFACTS = ROOT / "artifacts"                                              # curated (weights, manifolds, paper)
ACTIVATIONS = DATA / "activations"
LOGS = DATA / "logs"
WEIGHTS = ARTIFACTS / "weights"
MANIFOLDS = ARTIFACTS / "manifolds"

# Library surface, imported after the constants. ``bae.model`` registers every AE kind;
# ``bae.data`` / ``bae.train`` hold the cache reader and the optimizer + sparsifier.
from bae.data import Activations  # noqa: E402
from bae.model import Autoencoder, Baseline, Composite, Config, Primitive, Quadratic  # noqa: E402
from bae.train import Aurora, Sparsifier  # noqa: E402

__all__ = [
    "Activations",
    "Aurora",
    "Autoencoder",
    "Baseline",
    "Composite",
    "Config",
    "Primitive",
    "Quadratic",
    "Sparsifier",
]
