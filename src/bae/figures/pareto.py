"""Pareto frontier — reconstruction NMSE vs activation density across the α-sweep.

For each (kind, α) hsweep checkpoint, evaluate ``loss_fn`` on the fixed eval batch and
read off ``mse`` and ``density`` from its metrics. Three curves: atomic (no D), composite
(C + sparsifier on), quadratic (C + sparsifier off). Lower-left is better: sparser
activations *and* lower recon error.

Composite pulls the 2×-trained ``hsweep2x`` checkpoints; atomic and quadratic use
the standard ``hsweep`` checkpoints.
"""
import pathlib

import plotly.graph_objects as go
import polars as pl

from bae import ACTIVATIONS
from bae.figures import ALPHAS, BASE, D_MODEL, HOOK, LAYER, MODEL_NAME, load_ae
from bae.figures.theme import COLORS
from bae.utils import Activations

EVAL_TOKENS = 8192                                                          # one full training batch (32 × 256)

KINDS = (
    ("atomic",    "hsweep",   {"d_latent": D_MODEL * 16}),
    ("composite", "hsweep2x", {"d_hidden": D_MODEL * 16, "d_latent": D_MODEL * 8}),
    ("quadratic", "hsweep",   {"d_hidden": D_MODEL * 16, "d_latent": D_MODEL * 8}),
)


def prepare(cache_dir: pathlib.Path) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    acts, *_ = next(iter(Activations(path=ACTIVATIONS / BASE, batch_size=EVAL_TOKENS,
                                     model_name=MODEL_NAME, layer=LAYER, hook=HOOK)))
    acts = acts.cuda().bfloat16()
    for kind, tag, dims in KINDS:
        rows = []
        for h in ALPHAS:
            ae = load_ae(kind, h, tag, dims)
            _, m = ae.loss_fn(acts)
            rows.append({"alpha": h, "mse": float(m["mse"]), "density": float(m["density"])})
        pl.DataFrame(rows).write_ipc(cache_dir / f"{kind}.feather")


def plot(cache_dir: pathlib.Path) -> go.Figure:
    fig = go.Figure()
    for kind, _tag, _dims in KINDS:
        df = pl.read_ipc(cache_dir / f"{kind}.feather").sort("alpha")
        fig.add_scatter(x=df["density"], y=df["mse"], mode="lines+markers",
                        name=f"<b>{kind}</b>",
                        line={"color": COLORS[kind], "width": 2},
                        marker={"size": 8, "color": COLORS[kind]})
    fig.update_xaxes(title="<b>density</b>  (←  sparser   denser  →)", range=[0, 0.81])
    fig.update_yaxes(title="<b>NMSE</b>")
    return fig.update_layout(width=720, height=480, showlegend=True,
                             legend={"orientation": "h", "yanchor": "bottom", "y": 1.02,
                                         "xanchor": "center", "x": 0.5})
