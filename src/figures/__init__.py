"""Two-stage figure pipeline.

Each figure module exports::

    def prepare(cache_dir: pathlib.Path) -> None:    # GPU; writes files
    def plot(cache_dir: pathlib.Path) -> go.Figure:  # GPU-free; reads files

``cli/prepare.py`` runs ``prepare`` and ``cli/plot.py`` runs ``plot`` and writes
``<name>.{pdf,png}`` per :data:`FORMATS`. Importing this package registers the
``paper`` plotly template as the default — every figure inherits.
"""
import pathlib

from torch.backends import opt_einsum

from figures import theme as _theme

_ = _theme  # importing theme registers the plotly template as the default
opt_einsum.strategy = "auto-hq"                                             # bilinear tile-pair einsums OOM without it

FIGS = pathlib.Path("artifacts/figures")
CACHE = FIGS / "cache"
FORMATS = ("pdf", "png")
FIGURES = ("composites", "feature", "layers", "pareto", "similarity")       # drives `--list`

# Eval rig — single source of truth, every figure imports as needed.
MODEL_NAME = "Qwen/Qwen3.5-0.8B"
D_MODEL = 1024                                                              # Qwen3.5-0.8B hidden size
LAYER = 18
HOOK = "mlp"
EVAL_TOKENS = 8192                                                          # one full training batch (32 × 256)
