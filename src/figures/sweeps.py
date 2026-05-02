"""Figure 2 — reconstruction error per layer (grouped bars).

Four bars per layer: ``mixed`` (production sparse-D bilinear AE), ``dense`` (mixed
architecture with sparsifier off; ``nnz=1``), ``vanilla`` (no D bottleneck), and
``topk`` (k=64 SAE baseline). The topk bar is internally stacked: lower segment is
the *raw* TopK MSE, the lighter upper segment is the paper §D correction
(``S ≈ 2s − s²/2``) bringing it into the same product-space units as the bilinear AEs.

Heights of unrun-yet variants come from a small mock so the layout locks in before
GPU work. When checkpoints land, ``compute()`` picks them up via ``load_ae``.
"""
import plotly.graph_objects as go
import polars as pl

from autoencoders import WEIGHTS
from autoencoders.base import Config
from figures._constants import COLORS, GRID, style
from figures._eval import MODEL_NAME, eval_mse, get_eval_batch, load_ae

LAYERS = (0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22)

# Mock fallbacks so the figure renders before the sweeps run. Replace by deleting cache
# (uv run plot sweeps -r) once real lsweep / hsweep / vanilla / topk checkpoints exist.
LAYER_MOCK = {
    "mixed":   (0.45, 0.38, 0.34, 0.32, 0.31, 0.30, 0.30, 0.31, 0.32, 0.34, 0.39, 0.48),
    "vanilla": (0.50, 0.43, 0.39, 0.37, 0.36, 0.35, 0.35, 0.36, 0.37, 0.39, 0.44, 0.55),
    "dense":   (0.42, 0.36, 0.33, 0.31, 0.30, 0.29, 0.29, 0.30, 0.31, 0.33, 0.38, 0.46),
    "topk":    (0.30, 0.25, 0.22, 0.21, 0.20, 0.20, 0.20, 0.20, 0.21, 0.22, 0.25, 0.32),
}

GREY_RAW = "#7A7A7A"                                                        # raw TopK MSE
GREY_CORR = "#C0C0C0"                                                       # paper §D doubling correction


def _exists(*, kind: str, layer: int, hoyer: float, tag: str) -> bool:
    name = Config(kind=kind, layer=layer, expansion=16, bottleneck=8,
                  hoyer=hoyer, tags=(tag,)).name
    return (WEIGHTS / MODEL_NAME.lower().split("/")[-1] / name / "model.safetensors").exists()


def compute() -> dict:
    layer_results = {}
    for kind in ("mixed", "vanilla", "dense", "topk"):
        col = []
        for i, layer in enumerate(LAYERS):
            if _exists(kind=kind, layer=layer, hoyer=0.3, tag="lsweep"):
                ae = load_ae(kind=kind, expansion=16, bottleneck=8, hoyer=0.3, layer=layer, tag="lsweep")
                col.append(eval_mse(ae, get_eval_batch(layer=layer)))
            else:
                col.append(LAYER_MOCK[kind][i])
        layer_results[kind] = col
    return {"layer": pl.DataFrame({"layer": LAYERS, **layer_results})}


def render(data: dict):
    layer_df = data["layer"].sort("layer")

    fig = go.Figure()
    fig.add_trace(go.Bar(name="<b>dense</b>", x=layer_df["layer"], y=layer_df["dense"],
                         marker_color=COLORS["dense"], offsetgroup="dense"))
    fig.add_trace(go.Bar(name="<b>sparse</b>", x=layer_df["layer"], y=layer_df["mixed"],
                         marker_color=COLORS["mixed"], offsetgroup="mixed"))
    fig.add_trace(go.Bar(name="<b>identity</b>", x=layer_df["layer"], y=layer_df["vanilla"],
                         marker_color=COLORS["vanilla"], offsetgroup="vanilla"))
    topk = layer_df["topk"]
    correction = topk * (1 - topk / 2)                                      # S − s = s − s²/2 (paper §D)
    fig.add_trace(go.Bar(name="<b>topk</b> (raw)", x=layer_df["layer"], y=topk,
                         marker_color=GREY_RAW, offsetgroup="topk"))
    fig.add_trace(go.Bar(name="<b>topk</b> (corrected)", x=layer_df["layer"], y=correction,
                         base=topk, marker_color=GREY_CORR, offsetgroup="topk"))
    fig.update_xaxes(title="<b>Layer</b>", tickvals=layer_df["layer"],
                     gridcolor=GRID)
    fig.update_yaxes(title="<b>NMSE</b>", gridcolor=GRID)
    fig.update_layout(
        barmode="group",
        legend=dict(orientation="h", yanchor="bottom", y=1.04,
                    xanchor="center", x=0.5),
    )
    return style(fig, width=1300, height=440, showlegend=True)
