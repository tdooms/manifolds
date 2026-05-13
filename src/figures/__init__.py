"""Two-stage figure pipeline.

Each figure module exports::

    def prepare(cache_dir: pathlib.Path) -> None:    # GPU; writes files
    def plot(cache_dir: pathlib.Path) -> go.Figure:  # GPU-free; reads files

``cli/prepare.py`` runs ``prepare`` and ``cli/plot.py`` runs ``plot`` and writes
``<name>.{pdf,png}`` per :data:`FORMATS`. Importing this package registers the
``paper`` plotly template as the default — every figure inherits.

Eval rigs (model_name / layer / hook / d_model / token budget) belong to the
figure module that uses them, not here — each figure declares what it operates on.
"""
import pathlib

from torch.backends import opt_einsum

from figures import theme as _theme

_ = _theme  # importing theme registers the plotly template as the default
opt_einsum.strategy = "auto-hq"                                             # bilinear tile-pair einsums OOM without it

FIGS = pathlib.Path("artifacts/paper/figures")
CACHE = FIGS / "cache"
FORMATS = ("pdf", "png")
FIGURES = ("composites", "feature", "layers", "layers_gemma", "layers_llama", "pareto", "similarity")
