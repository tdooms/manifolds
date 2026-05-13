"""Pareto frontier — reconstruction NMSE vs activation Hoyer density across the α-sweep.

For each (kind, α) hsweep checkpoint, evaluate ``loss_fn`` on the fixed eval batch and
read off ``mse`` and ``hoyer`` from its metrics. Three curves: atomic (no D), composite
(D + sparsifier on), quadratic (D + sparsifier off). Lower-left is better: sparser
activations *and* lower recon error.

Composite pulls the 2×-trained ``hsweep2x`` checkpoints; atomic and quadratic use
the standard ``hsweep`` checkpoints.
"""
import pathlib

import plotly.graph_objects as go
import polars as pl
import torch

from autoencoders import ACTIVATIONS, WEIGHTS, Autoencoder, Config
from autoencoders.utils import Activations
from figures.theme import COLORS, HOYERS

MODEL_NAME = "Qwen/Qwen3.5-0.8B"
D_MODEL = 1024
LAYER = 18
HOOK = "mlp"
EVAL_TOKENS = 8192                                                          # one full training batch (32 × 256)
BASE = f"{MODEL_NAME.lower().split('/')[-1]}-l{LAYER:02d}-{HOOK}"

KINDS = (
    ("atomic",    "hsweep",   dict(d_latent=D_MODEL * 16)),
    ("composite", "hsweep2x", dict(d_hidden=D_MODEL * 16, d_latent=D_MODEL * 8)),
    ("quadratic", "hsweep",   dict(d_hidden=D_MODEL * 16, d_latent=D_MODEL * 8)),
)


def prepare(cache_dir: pathlib.Path) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    acts, *_ = next(iter(Activations(path=ACTIVATIONS / BASE,
                                     batch_size=EVAL_TOKENS,
                                     model_name=MODEL_NAME, layer=LAYER, hook=HOOK)))
    acts = acts.cuda().bfloat16()
    for kind, tag, dims in KINDS:
        rows = []
        for h in HOYERS:
            name = Config(kind=kind, d_model=D_MODEL, hoyer=h, tags=(tag,), **dims).name
            ae = Autoencoder.from_path(WEIGHTS / BASE / name).cuda().bfloat16()
            ae.canonicalize()
            with torch.no_grad():
                _, m = ae.loss_fn(acts, torch.zeros((), device=acts.device))
            rows.append({"alpha": h, "mse": float(m["mse"]), "hoyer": float(m["hoyer"])})
        pl.DataFrame(rows).write_ipc(cache_dir / f"{kind}.feather")


def plot(cache_dir: pathlib.Path) -> go.Figure:
    fig = go.Figure()
    for kind, _tag, _dims in KINDS:
        df = pl.read_ipc(cache_dir / f"{kind}.feather").sort("alpha")
        fig.add_scatter(x=df["hoyer"], y=df["mse"], mode="lines+markers",
                        name=f"<b>{kind}</b>",
                        line=dict(color=COLORS[kind], width=2),
                        marker=dict(size=8, color=COLORS[kind]))
    fig.update_xaxes(title="<b>Hoyer density</b>  (←  sparser   denser  →)", range=[0, 0.81])
    fig.update_yaxes(title="<b>NMSE</b>")
    return fig.update_layout(width=720, height=480, showlegend=True,
                             legend=dict(orientation="h", yanchor="bottom", y=1.02,
                                         xanchor="center", x=0.5))
