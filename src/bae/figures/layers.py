"""Reconstruction error per layer — grouped bars across the lsweep checkpoints.

Four bars per layer: ``quadratic`` (Composite, sparsifier off — full ``D``),
``composite`` (Composite, sparsifier on — sparse ``D``), ``atomic`` (no ``D``
bottleneck), and ``baseline`` (k=32 linear SAE baseline).

The bilinear AEs already report product-space NMSE ``S = ‖x̂x̂ᵀ - xxᵀ‖²/‖x‖⁴``
directly from their ``loss_fn``. Baseline reports vector NMSE ``s = ‖x̂ - x‖²/‖x‖²``,
so we cache its ``s`` and per-token recon norm ``n = ‖x̂‖²/‖x‖²`` and convert at
plot time via the closed form (paper §D)::

    S = ½(1 - n)² + s(1 + n) - ½s²

The baseline bar is stacked: lower segment is raw ``s``, lighter upper segment is the
``S - s`` correction.

Per-base config tuples below; ``prepare(cache_dir)`` and ``plot(cache_dir)`` walk
the active one. The active config is picked by `figures.layers.BASE` — set to
"qwen", "gemma", or "llama" in code (`prepare`/`plot` know which cache to look at
because every figure already has its own cache_dir).
"""
import pathlib
from itertools import product

import plotly.graph_objects as go
import polars as pl
import torch

from bae import ACTIVATIONS, WEIGHTS, Autoencoder, Config
from bae.analysis.forms import canonicalize
from bae.figures import HOOK
from bae.figures.theme import COLORS
from bae.utils import Activations

EVAL_TOKENS = 8192                                                          # one full training batch (32 × 256)


# (model_name, d_model, layers, kinds-with-load-kwargs). One row per base; the figure
# module exports one entry per row, e.g. `layers_qwen`, `layers_gemma`, `layers_llama`.
BASES = {
    "qwen": ("Qwen/Qwen3.5-0.8B", 1024, (0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22), 16, 8),
    "gemma": ("google/gemma-3-1b-pt", 1152, (0, 6, 12, 18, 24), 16, 8),
    "llama": ("meta-llama/Llama-3.2-1B", 2048, (0, 4, 8, 12, 15), 8, 4),
}


def _kinds(d_model: int, x_hidden: int, x_latent: int):
    """Per-base KINDS table. ``x_hidden`` / ``x_latent`` are expansion factors over d_model."""
    return (
        ("composite", {"d_hidden": d_model * x_hidden, "d_latent": d_model * x_latent, "alpha": 0.3}),
        ("atomic",    {"d_latent": d_model * x_hidden, "alpha": 0.3}),
        ("quadratic", {"d_hidden": d_model * x_hidden, "d_latent": d_model * x_latent, "alpha": 0.3}),
        ("baseline",      {"d_latent": d_model * x_latent, "k": 32, "alpha": 0}),
    )


@torch.no_grad()
def _prepare(cache_dir: pathlib.Path, model_name: str, d_model: int, layers: tuple, kinds: tuple) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    short = model_name.lower().split("/")[-1]
    bases = {layer: f"{short}-l{layer:02d}-{HOOK}" for layer in layers}
    acts = {layer: next(iter(Activations(path=ACTIVATIONS / bases[layer],
                                         batch_size=EVAL_TOKENS,
                                         model_name=model_name, layer=layer, hook=HOOK)))[0].cuda().bfloat16()
            for layer in layers}
    cols = {kind: [] for kind, _ in kinds}
    cols["baseline_n"] = []                                                     # ‖x̂‖²/‖x‖² for the §D conversion
    for (kind, kw), layer in product(kinds, layers):
        name = Config(kind=kind, d_model=d_model, tags=("lsweep",), **kw).name
        ae = Autoencoder.from_path(WEIGHTS / bases[layer] / name).cuda().bfloat16()
        canonicalize(ae)
        _, m = ae.loss_fn(acts[layer])
        cols[kind].append(float(m["mse"]))
        if kind == "baseline":
            recon_sq, _, target = ae.reconstruction(ae(acts[layer]), acts[layer])
            cols["baseline_n"].append(float((recon_sq / target.clamp_min(1e-6)).mean()))
    pl.DataFrame({"layer": list(layers), **cols}).write_ipc(cache_dir / "layers.feather")


def _plot(cache_dir: pathlib.Path) -> go.Figure:
    df = pl.read_ipc(cache_dir / "layers.feather").sort("layer")
    fig = go.Figure()
    for kind in ("quadratic", "composite", "atomic"):
        fig.add_bar(name=f"<b>{kind}</b>", x=df["layer"], y=df[kind],
                    marker_color=COLORS[kind], offsetgroup=kind)
    s, n = df["baseline"], df["baseline_n"]
    # Paper §D: product-space NMSE S = ½(1-n)² + s(1+n) - ½s², from vector NMSE s and recon norm n.
    correction = 0.5 * (1 - n) ** 2 + s * (1 + n) - 0.5 * s ** 2 - s
    fig.add_bar(name="<b>baseline</b> (raw)", x=df["layer"], y=s,
                marker_color=COLORS["baseline"], offsetgroup="baseline")
    fig.add_bar(name="<b>baseline</b> (corrected)", x=df["layer"], y=correction, base=s,
                marker_color=COLORS["baseline"], opacity=0.5, offsetgroup="baseline")
    fig.update_xaxes(title="<b>Layer</b>", tickvals=df["layer"])
    fig.update_yaxes(title="<b>NMSE</b>")
    return fig.update_layout(width=1300, height=440, barmode="group", showlegend=True,
                             legend={"orientation": "h", "yanchor": "bottom", "y": 1.04,
                                         "xanchor": "center", "x": 0.5})


def _make(name: str):
    """Generate (prepare, plot) bound to one base. Each figure module needs both."""
    model_name, d_model, layers, x_hidden, x_latent = BASES[name]
    kinds = _kinds(d_model, x_hidden, x_latent)
    return (lambda d: _prepare(d, model_name, d_model, layers, kinds), _plot)


# Public per-base entry points — figures.{layers, layers_gemma, layers_llama} call sites.
prepare,        plot        = _make("qwen")
prepare_gemma,  plot_gemma  = _make("gemma")
prepare_llama,  plot_llama  = _make("llama")
