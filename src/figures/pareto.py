"""Pareto frontier — reconstruction NMSE vs activation Hoyer density across the α-sweep.

For each (kind, α) hsweep checkpoint, evaluate ``loss_fn`` on the fixed eval batch and
read off ``train/mse`` and ``train/hoyer``. Three curves: identity (vanilla, no D),
sparse (mixed kind, sparsifier on), dense (mixed kind, sparsifier off). Lower-left is
better: sparser activations *and* lower recon error.

Mixed pulls the 2×-trained ``hsweep2x`` checkpoints; identity (=vanilla) and dense use
the standard ``hsweep`` checkpoints.
"""
import pathlib

import plotly.graph_objects as go
import polars as pl
import torch
from torch.backends import opt_einsum

from autoencoders import Autoencoder
from autoencoders.paths import base_name, cache_path
from autoencoders.utils import Cache
from figures import D_MODEL, EVAL_TOKENS, HOOK, LAYER, MODEL_NAME
from figures.theme import COLORS, DISPLAY_NAMES, HOYERS

opt_einsum.strategy = "auto-hq"

KINDS = (
    ("vanilla", "hsweep",   dict(d_latent=D_MODEL * 16)),
    ("mixed",   "hsweep2x", dict(d_hidden=D_MODEL * 16, d_latent=D_MODEL * 8)),
    ("dense",   "hsweep",   dict(d_hidden=D_MODEL * 16, d_latent=D_MODEL * 8)),
)


def prepare(cache_dir: pathlib.Path) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    acts, *_ = next(iter(Cache(cache_path(base_name(MODEL_NAME), LAYER, HOOK),
                               batch_size=EVAL_TOKENS, model_name=MODEL_NAME, layer=LAYER, hook=HOOK)))
    acts = acts.cuda().bfloat16()
    for kind, tag, dims in KINDS:
        rows = []
        for h in HOYERS:
            ae = Autoencoder.load(MODEL_NAME, kind, layer=LAYER, d_model=D_MODEL,
                                  hoyer=h, tags=(tag,), **dims).cuda().bfloat16()
            ae.canonicalize()
            with torch.no_grad():
                _, m = ae.loss_fn(acts, torch.zeros((), device="cuda"))
            rows.append({"alpha": h, "mse": float(m["train/mse"]), "hoyer": float(m["train/hoyer"])})
        pl.DataFrame(rows).write_ipc(cache_dir / f"{kind}.feather")


def plot(cache_dir: pathlib.Path) -> go.Figure:
    fig = go.Figure()
    for kind, _tag, _dims in KINDS:
        df = pl.read_ipc(cache_dir / f"{kind}.feather").sort("alpha")
        fig.add_scatter(x=df["hoyer"], y=df["mse"], mode="lines+markers",
                        name=f"<b>{DISPLAY_NAMES[kind]}</b>",
                        line=dict(color=COLORS[kind], width=2),
                        marker=dict(size=8, color=COLORS[kind]))
    fig.update_xaxes(title="<b>Hoyer density</b>  (←  sparser   denser  →)", range=[0, 0.81])
    fig.update_yaxes(title="<b>NMSE</b>")
    return fig.update_layout(width=720, height=480, showlegend=True,
                             legend=dict(orientation="h", yanchor="bottom", y=1.02,
                                         xanchor="center", x=0.5))
