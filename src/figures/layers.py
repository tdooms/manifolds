"""Reconstruction error per layer — grouped bars across the lsweep checkpoints.

Four bars per layer: ``dense`` (mixed architecture, sparsifier off), ``mixed`` (paper
sparse-D bilinear AE), ``vanilla`` (no D bottleneck), and ``topk`` (k=64 SAE baseline).
The topk bar is internally stacked: lower segment is the *raw* TopK MSE, the lighter
upper segment is the paper §D correction (``s − s²/2``) bringing it into the same
product-space units as the bilinear AEs.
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
# (kind, load-dims). Composite kinds (mixed/dense) carry d_hidden; vanilla/topk don't.
KINDS = (
    ("mixed",   dict(d_hidden=D_MODEL * 16, d_latent=D_MODEL * 8)),
    ("vanilla", dict(d_latent=D_MODEL * 16)),
    ("dense",   dict(d_hidden=D_MODEL * 16, d_latent=D_MODEL * 8)),
    ("topk",    dict(d_latent=D_MODEL * 16, k=64)),
)
GREY_RAW = "#7A7A7A"                                                        # raw TopK MSE
GREY_CORR = "#C0C0C0"                                                       # paper §D doubling correction


def prepare(cache_dir: pathlib.Path) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    base = base_name(MODEL_NAME)
    # One Cache iteration per layer, reused across all kinds.
    acts = {layer: next(iter(Cache(cache_path(base, layer, HOOK), batch_size=EVAL_TOKENS,
                                   model_name=MODEL_NAME, layer=layer, hook=HOOK)))[0].cuda().bfloat16()
            for layer in LAYERS}
    cols = {kind: [] for kind, _ in KINDS}
    for (kind, dims), layer in product(KINDS, LAYERS):
        ae = Autoencoder.load(MODEL_NAME, kind, layer=layer, d_model=D_MODEL,
                              hoyer=0.3, tags=("lsweep",), **dims).cuda().bfloat16()
        ae.canonicalize()
        with torch.no_grad():
            _, m = ae.loss_fn(acts[layer], torch.zeros((), device="cuda"))
        cols[kind].append(float(m["train/mse"]))
    pl.DataFrame({"layer": list(LAYERS), **cols}).write_ipc(cache_dir / "layers.feather")


def plot(cache_dir: pathlib.Path) -> go.Figure:
    df = pl.read_ipc(cache_dir / "layers.feather").sort("layer")
    fig = go.Figure()
    for kind, label in (("dense", "dense"), ("mixed", "sparse"), ("vanilla", "identity")):
        fig.add_bar(name=f"<b>{label}</b>", x=df["layer"], y=df[kind],
                    marker_color=COLORS[kind], offsetgroup=kind)
    topk = df["topk"]
    correction = topk * (1 - topk / 2)                                      # S − s = s − s²/2 (paper §D)
    fig.add_bar(name="<b>topk</b> (raw)", x=df["layer"], y=topk,
                marker_color=GREY_RAW, offsetgroup="topk")
    fig.add_bar(name="<b>topk</b> (corrected)", x=df["layer"], y=correction,
                base=topk, marker_color=GREY_CORR, offsetgroup="topk")
    fig.update_xaxes(title="<b>Layer</b>", tickvals=df["layer"])
    fig.update_yaxes(title="<b>NMSE</b>")
    return fig.update_layout(width=1300, height=440, barmode="group", showlegend=True,
                             legend=dict(orientation="h", yanchor="bottom", y=1.04,
                                         xanchor="center", x=0.5))
