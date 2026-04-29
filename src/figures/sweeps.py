"""Figure 2 — layer + sparsity sweeps.

Two stacked panels, both grouped bars for visual uniformity:

* Top: reconstruction error per **layer**. Three bars per layer: ``mixed`` (production
  bilinear AE), ``vanilla`` (no D bottleneck), and ``topk`` (k=64 SAE baseline). The
  topk bar is internally stacked: the lower segment is the *raw* TopK MSE, the lighter
  upper segment is the paper §D correction (``S ≈ 2s − s²/2``) bringing it into the
  same product-space units as the bilinear AEs — so the visible bar height is the
  fair comparison value while still showing the raw measurement.

* Bottom: reconstruction error per **Hoyer α** at fixed layer 18. Two bars per α:
  ``mixed`` and ``vanilla``. (TopK has no α; sparsity is fixed by ``k``.)

Heights of unrun-yet variants come from a small mock so the layout locks in before
GPU work. When the lsweep / hsweep checkpoints land, ``compute()`` picks them up
automatically via the ``load_ae`` path.
"""
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from figures._constants import COLORS, GRID, style
from figures._eval import eval_mse, get_eval_batch, load_ae

LAYERS = (0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22)
HOYERS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)

# Mock fallbacks so the figure renders before the sweeps run. Replace by deleting cache
# (uv run plot sweeps -r) once real lsweep / hsweep / vanilla / topk checkpoints exist.
LAYER_MOCK = {
    "mixed":   (0.45, 0.38, 0.34, 0.32, 0.31, 0.30, 0.30, 0.31, 0.32, 0.34, 0.39, 0.48),
    "vanilla": (0.50, 0.43, 0.39, 0.37, 0.36, 0.35, 0.35, 0.36, 0.37, 0.39, 0.44, 0.55),
    "topk":    (0.30, 0.25, 0.22, 0.21, 0.20, 0.20, 0.20, 0.20, 0.21, 0.22, 0.25, 0.32),
}
HOYER_MOCK = {
    "mixed":   (0.30, 0.31, 0.32, 0.33, 0.34, 0.36, 0.38, 0.40, 0.42, 0.45, 0.50),
    "vanilla": (0.36, 0.37, 0.38, 0.39, 0.40, 0.41, 0.43, 0.45, 0.48, 0.51, 0.55),
}

GREY_RAW = "#7A7A7A"                                                        # raw TopK MSE
GREY_CORR = "#C0C0C0"                                                       # paper §D doubling correction


def _try_load(*, kind: str, layer: int = 18, hoyer: float = 0.3, tag: str = ""):
    try:
        return load_ae(kind=kind, expansion=16, bottleneck=8, hoyer=hoyer, layer=layer, tag=tag)
    except FileNotFoundError:
        return None


def compute() -> dict:
    acts = get_eval_batch()                                                 # only used for h-sweep (layer 18)
    results = {"layer": {}, "alpha": {}}

    # Layer sweep — needs each layer's own activation cache to evaluate honestly.
    # Until those are built, fall back to mock per (kind, layer).
    for kind in ("mixed", "vanilla", "topk"):
        col = []
        for i, layer in enumerate(LAYERS):
            ae = _try_load(kind=kind, layer=layer, tag="lsweep")
            if ae is not None:
                acts_layer = get_eval_batch(layer=layer)                    # per-layer cache
                col.append(eval_mse(ae, acts_layer))
            else:
                col.append(LAYER_MOCK[kind][i])
        results["layer"][kind] = col

    # Hoyer sweep — all at layer 18, same fixed batch for every checkpoint.
    for kind in ("mixed", "vanilla"):
        col = []
        for i, h in enumerate(HOYERS):
            ae = _try_load(kind=kind, hoyer=h, tag="hsweep")
            if ae is not None:
                col.append(eval_mse(ae, acts))
            else:
                col.append(HOYER_MOCK[kind][i])
        results["alpha"][kind] = col

    return {
        "layer": pl.DataFrame({"layer": LAYERS, **results["layer"]}),
        "alpha": pl.DataFrame({"alpha": HOYERS, **results["alpha"]}),
    }


def render(data: dict):
    layer_df = data["layer"].sort("layer").to_pandas()
    alpha_df = data["alpha"].sort("alpha").to_pandas()

    fig = make_subplots(
        rows=2, cols=1, vertical_spacing=0.20,
        subplot_titles=("<b>Reconstruction error vs. layer</b>",
                        "<b>Reconstruction error vs. sparsity penalty α</b>"),
    )

    # Layer panel — three grouped bars, topk is internally stacked
    fig.add_trace(go.Bar(name="mixed", x=layer_df["layer"], y=layer_df["mixed"],
                         marker_color=COLORS["mixed"], offsetgroup="mixed"), row=1, col=1)
    fig.add_trace(go.Bar(name="vanilla", x=layer_df["layer"], y=layer_df["vanilla"],
                         marker_color=COLORS["vanilla"], offsetgroup="vanilla"), row=1, col=1)
    topk = layer_df["topk"].to_numpy()
    correction = topk * (1 - topk / 2)                                      # S - s = s - s²/2 (paper §D)
    fig.add_trace(go.Bar(name="topk (raw)", x=layer_df["layer"], y=topk,
                         marker_color=GREY_RAW, offsetgroup="topk"), row=1, col=1)
    fig.add_trace(go.Bar(name="topk (corrected)", x=layer_df["layer"], y=correction,
                         base=topk, marker_color=GREY_CORR, offsetgroup="topk"), row=1, col=1)
    fig.update_xaxes(title="<b>Layer</b>", tickvals=layer_df["layer"].tolist(),
                     gridcolor=GRID, row=1, col=1)
    fig.update_yaxes(title="<b>MSE</b>", gridcolor=GRID, row=1, col=1)

    # Hoyer panel — two grouped bars
    fig.add_trace(go.Bar(name="mixed", x=[f"{a:g}" for a in alpha_df["alpha"]], y=alpha_df["mixed"],
                         marker_color=COLORS["mixed"], offsetgroup="mixed",
                         showlegend=False), row=2, col=1)
    fig.add_trace(go.Bar(name="vanilla", x=[f"{a:g}" for a in alpha_df["alpha"]], y=alpha_df["vanilla"],
                         marker_color=COLORS["vanilla"], offsetgroup="vanilla",
                         showlegend=False), row=2, col=1)
    fig.update_xaxes(title="<b>α</b>", gridcolor=GRID, row=2, col=1)
    fig.update_yaxes(title="<b>MSE</b>", gridcolor=GRID, row=2, col=1)

    fig.update_layout(barmode="group", legend=dict(orientation="h", yanchor="bottom", y=1.05, x=0))
    fig.update_annotations(font_size=12)
    return style(fig, width=820, height=560, showlegend=True)
