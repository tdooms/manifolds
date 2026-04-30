"""Figure 2 — layer sweep + α-Pareto.

Two side-by-side panels:

* Left: reconstruction error per **layer** (grouped bars). Three bars per layer:
  ``mixed`` (production bilinear AE), ``vanilla`` (no D bottleneck), and ``topk`` (k=64
  SAE baseline). The topk bar is internally stacked: lower segment is the *raw* TopK
  MSE, the lighter upper segment is the paper §D correction (``S ≈ 2s − s²/2``)
  bringing it into the same product-space units as the bilinear AEs.

* Right: **Pareto frontier** over Hoyer-α at layer 18 — reconstruction MSE vs.
  activation Hoyer density. Each point is one (kind, α) checkpoint, lower-left is
  better.

Heights of unrun-yet variants come from a small mock so the layout locks in before
GPU work. When checkpoints land, ``compute()`` picks them up via ``load_ae``.
"""
import plotly.graph_objects as go
import polars as pl
import torch
from plotly.subplots import make_subplots
from torch.backends import opt_einsum

from figures._constants import COLORS, GRID, style
from figures._eval import eval_mse, get_eval_batch, load_ae

opt_einsum.strategy = "auto-hq"

LAYERS = (0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22)
HOYERS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)

# Mock fallbacks so the figure renders before the sweeps run. Replace by deleting cache
# (uv run plot sweeps -r) once real lsweep / hsweep / vanilla / topk checkpoints exist.
LAYER_MOCK = {
    "mixed":   (0.45, 0.38, 0.34, 0.32, 0.31, 0.30, 0.30, 0.31, 0.32, 0.34, 0.39, 0.48),
    "vanilla": (0.50, 0.43, 0.39, 0.37, 0.36, 0.35, 0.35, 0.36, 0.37, 0.39, 0.44, 0.55),
    "topk":    (0.30, 0.25, 0.22, 0.21, 0.20, 0.20, 0.20, 0.20, 0.21, 0.22, 0.25, 0.32),
}

GREY_RAW = "#7A7A7A"                                                        # raw TopK MSE
GREY_CORR = "#C0C0C0"                                                       # paper §D doubling correction


def _try_load(*, kind: str, layer: int = 18, hoyer: float = 0.3, tag: str = ""):
    try:
        return load_ae(kind=kind, expansion=16, bottleneck=8, hoyer=hoyer, layer=layer, tag=tag)
    except FileNotFoundError:
        return None


@torch.no_grad()
def _eval_pareto(ae, acts) -> tuple[float, float]:
    """One ``loss_fn`` call → (mse, mean per-composite Hoyer density)."""
    _, m = ae.loss_fn(acts, torch.tensor(0.0).cuda())
    return float(m["train/mse"]), float(m["train/hoyer"])


def compute() -> dict:
    acts = get_eval_batch()                                                 # for the Pareto panel (layer 18)
    layer_results = {}

    for kind in ("mixed", "vanilla", "topk"):
        col = []
        for i, layer in enumerate(LAYERS):
            ae = _try_load(kind=kind, layer=layer, tag="lsweep")
            if ae is not None:
                acts_layer = get_eval_batch(layer=layer)
                col.append(eval_mse(ae, acts_layer))
            else:
                col.append(LAYER_MOCK[kind][i])
        layer_results[kind] = col

    pareto = {"mixed": [], "vanilla": []}
    for kind in ("mixed", "vanilla"):
        for h in HOYERS:
            ae = _try_load(kind=kind, hoyer=h, tag="hsweep")
            if ae is None:
                continue
            mse, hoyer_d = _eval_pareto(ae, acts)
            pareto[kind].append({"alpha": h, "mse": mse, "hoyer": hoyer_d})

    return {
        "layer": pl.DataFrame({"layer": LAYERS, **layer_results}),
        "pareto_mixed":   pl.DataFrame(pareto["mixed"]),
        "pareto_vanilla": pl.DataFrame(pareto["vanilla"]),
    }


def render(data: dict):
    layer_df = data["layer"].sort("layer").to_pandas()
    pareto_mixed = data["pareto_mixed"].sort("alpha").to_pandas()
    pareto_vanilla = data["pareto_vanilla"].sort("alpha").to_pandas()

    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.10,
                        column_widths=[0.58, 0.42])

    # Layer bars — three grouped, topk internally stacked. Bar legend at top-left.
    fig.add_trace(go.Bar(name="mixed", x=layer_df["layer"], y=layer_df["mixed"],
                         marker_color=COLORS["mixed"], offsetgroup="mixed",
                         legend="legend"), row=1, col=1)
    fig.add_trace(go.Bar(name="vanilla", x=layer_df["layer"], y=layer_df["vanilla"],
                         marker_color=COLORS["vanilla"], offsetgroup="vanilla",
                         legend="legend"), row=1, col=1)
    topk = layer_df["topk"].to_numpy()
    correction = topk * (1 - topk / 2)                                      # S − s = s − s²/2 (paper §D)
    fig.add_trace(go.Bar(name="topk (raw)", x=layer_df["layer"], y=topk,
                         marker_color=GREY_RAW, offsetgroup="topk",
                         legend="legend"), row=1, col=1)
    fig.add_trace(go.Bar(name="topk (corrected)", x=layer_df["layer"], y=correction,
                         base=topk, marker_color=GREY_CORR, offsetgroup="topk",
                         legend="legend"), row=1, col=1)
    fig.update_xaxes(title="<b>Layer</b>", tickvals=layer_df["layer"].tolist(),
                     gridcolor=GRID, row=1, col=1)
    fig.update_yaxes(title="<b>NMSE</b>", gridcolor=GRID, row=1, col=1)

    # Pareto — points labelled with α, lines connect within each kind. Own legend on the right.
    for df, kind, textpos in (
        (pareto_mixed, "mixed", "top right"),
        (pareto_vanilla, "vanilla", "bottom left"),
    ):
        fig.add_trace(go.Scatter(
            x=df["hoyer"], y=df["mse"],
            mode="lines+markers+text",
            name=kind,
            line=dict(color=COLORS[kind], width=2),
            marker=dict(size=8, color=COLORS[kind]),
            text=[f"α={a:g}" for a in df["alpha"]],
            textposition=textpos,
            textfont=dict(size=9, color=COLORS[kind]),
            legend="legend2",
        ), row=1, col=2)
    fig.update_xaxes(title="(←  sparser   denser  →)",
                     gridcolor=GRID, range=[0, 0.81], row=1, col=2)
    fig.update_yaxes(title="<b>NMSE</b>", gridcolor=GRID, row=1, col=2)

    # Two horizontal legends, each centred over its own panel.
    # Bar panel x-domain ≈ [0, 0.555], pareto panel x-domain ≈ [0.62, 1.0].
    fig.update_layout(
        barmode="group",
        legend=dict(orientation="h", yanchor="bottom", y=1.04,
                    xanchor="center", x=0.275),
        legend2=dict(orientation="h", yanchor="bottom", y=1.04,
                     xanchor="center", x=0.81),
    )
    return style(fig, width=1300, height=440, showlegend=True)
