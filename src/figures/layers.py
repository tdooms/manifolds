"""Reconstruction error per layer — grouped bars across the lsweep checkpoints.

Four bars per layer: ``dense`` (Composite, sparsifier off), ``sparse`` (Composite,
sparsifier on), ``identity`` (no D bottleneck), and ``topk`` (k=32 SAE baseline at
sparsity matched to the bilinear nnz=0.001). The topk bar is internally stacked:
lower segment is the *raw* TopK MSE, the lighter upper segment is the paper §D
correction (``s − s²/2``) bringing it into the same product-space units as the
bilinear AEs.
"""
import pathlib
from itertools import product

import plotly.graph_objects as go
import polars as pl
import torch

from autoencoders import Autoencoder
from autoencoders.paths import base_name, cache_path
from autoencoders.utils import Cache
from figures import D_MODEL, EVAL_TOKENS, HOOK, MODEL_NAME
from figures.theme import COLORS

LAYERS = (0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22)
# (kind, load-kwargs). Composite kinds carry d_hidden; identity/topk don't. topk is
# trained without a Hoyer reg (k is hard-clipped); the others use hoyer=0.3.
KINDS = (
    ("sparse",   dict(d_hidden=D_MODEL * 16, d_latent=D_MODEL * 8, hoyer=0.3)),
    ("identity", dict(d_latent=D_MODEL * 16, hoyer=0.3)),
    ("dense",    dict(d_hidden=D_MODEL * 16, d_latent=D_MODEL * 8, hoyer=0.3)),
    ("topk",     dict(d_latent=D_MODEL * 8, k=32, hoyer=0)),
)


def prepare(cache_dir: pathlib.Path) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    base = base_name(MODEL_NAME)
    # One Cache iteration per layer, reused across all kinds.
    acts = {layer: next(iter(Cache(cache_path(base, layer, HOOK), batch_size=EVAL_TOKENS,
                                   model_name=MODEL_NAME, layer=layer, hook=HOOK)))[0].cuda().bfloat16()
            for layer in LAYERS}
    cols = {kind: [] for kind, _ in KINDS}
    for (kind, kw), layer in product(KINDS, LAYERS):
        ae = Autoencoder.load(MODEL_NAME, kind, layer=layer, d_model=D_MODEL,
                              tags=("lsweep",), **kw).cuda().bfloat16()
        ae.canonicalize()
        with torch.no_grad():
            _, m = ae.loss_fn(acts[layer], torch.zeros((), device="cuda"))
        cols[kind].append(float(m["train/mse"]))
    pl.DataFrame({"layer": list(LAYERS), **cols}).write_ipc(cache_dir / "layers.feather")


def plot(cache_dir: pathlib.Path) -> go.Figure:
    df = pl.read_ipc(cache_dir / "layers.feather").sort("layer")
    fig = go.Figure()
    for kind in ("dense", "sparse", "identity"):
        fig.add_bar(name=f"<b>{kind}</b>", x=df["layer"], y=df[kind],
                    marker_color=COLORS[kind], offsetgroup=kind)
    topk = df["topk"]
    correction = topk * (1 - topk / 2)                                      # S − s = s − s²/2 (paper §D)
    fig.add_bar(name="<b>topk</b> (raw)", x=df["layer"], y=topk,
                marker_color=COLORS["topk"], offsetgroup="topk")
    fig.add_bar(name="<b>topk</b> (corrected)", x=df["layer"], y=correction, base=topk,
                marker_color=COLORS["topk"], opacity=0.5, offsetgroup="topk")
    fig.update_xaxes(title="<b>Layer</b>", tickvals=df["layer"])
    fig.update_yaxes(title="<b>NMSE</b>")
    return fig.update_layout(width=1300, height=440, barmode="group", showlegend=True,
                             legend=dict(orientation="h", yanchor="bottom", y=1.04,
                                         xanchor="center", x=0.5))
