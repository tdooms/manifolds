"""Two-stage figure pipeline.

Each figure module exports::

    def prepare(cache_dir: pathlib.Path) -> None:    # GPU; writes files
    def plot(cache_dir: pathlib.Path) -> go.Figure:  # GPU-free; reads files

``cli/figure.py`` runs them via the ``FIGURES`` registry below.

Importing this package registers the ``paper`` plotly template as the default —
every figure inherits.
"""
import pathlib

import torch
from torch.backends import opt_einsum

from bae import WEIGHTS, Autoencoder, Config
from bae.analysis.forms import canonicalize

FIGS = pathlib.Path("artifacts/paper/figures")
CACHE = FIGS / "cache"
FORMATS = ("pdf", "png")

# Paper-figure target — the AE family every paper figure renders against
# (excepting the per-base layers sweep). Centralised so a model swap is one
# edit, not three.
MODEL_NAME = "Qwen/Qwen3.5-0.8B"
D_MODEL = 1024
LAYER = 18
HOOK = "mlp"
BASE = f"{MODEL_NAME.lower().split('/')[-1]}-l{LAYER:02d}-{HOOK}"

# α-sweep grid for the hsweep checkpoints.
ALPHAS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)


def load_ae(kind: str, alpha: float, tag: str, dims: dict,
            *, dtype: torch.dtype = torch.bfloat16, base: str = BASE) -> Autoencoder:
    """Paper-figure AE loader: Config → path → from_path → cuda → dtype → canonicalize.
    Pass ``tag=""`` for un-tagged checkpoints (production composite)."""
    tags = (tag,) if tag else ()
    name = Config(kind=kind, d_model=D_MODEL, alpha=alpha, tags=tags, **dims).name
    ae = Autoencoder.from_path(WEIGHTS / base / name).cuda().to(dtype)
    canonicalize(ae)
    return ae


opt_einsum.strategy = "auto-hq"                                             # bilinear tile-pair einsums OOM without it

# Importing theme registers the plotly template as the default. Must come
# AFTER the constants above (figure modules below depend on them).
from bae.figures import theme as _theme  # noqa: E402

_ = _theme

# Figure registry: name → (prepare, plot). Explicit beats `importlib`. Each
# module's `prepare` / `plot` reads `figures.MODEL_NAME` / `BASE` / `ALPHAS`.
from bae.figures import composites, feature, layers, pareto, similarity  # noqa: E402

FIGURES = {
    "composites":   (composites.prepare,        composites.plot),
    "feature":      (feature.prepare,           feature.plot),
    "layers":       (layers.prepare,            layers.plot),
    "layers_gemma": (layers.prepare_gemma,      layers.plot_gemma),
    "layers_llama": (layers.prepare_llama,      layers.plot_llama),
    "pareto":       (pareto.prepare,            pareto.plot),
    "similarity":   (similarity.prepare,        similarity.plot),
}
