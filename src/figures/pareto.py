"""Pareto frontier — reconstruction MSE vs activation Hoyer density across the α-sweep.

For each (kind, α) hsweep checkpoint, evaluate ``loss_fn`` on the fixed eval batch
and read off ``train/mse`` and ``train/hoyer`` (mean per-composite density of the
post-offset activations). Plot the two-axis Pareto with ``mixed`` vs ``vanilla`` and
α-labels per point. Lower-left is better: sparser activations *and* lower recon error.
"""
import plotly.graph_objects as go
import polars as pl
import torch
from torch.backends import opt_einsum

from figures._constants import COLORS, GRID, style
from figures._eval import get_eval_batch, load_ae

opt_einsum.strategy = "auto-hq"

HOYERS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)


@torch.no_grad()
def _eval(ae, acts) -> tuple[float, float]:
    """Returns (mse, hoyer_density) from one ``loss_fn`` call."""
    _, m = ae.loss_fn(acts, torch.tensor(0.0).cuda())
    return float(m["train/mse"]), float(m["train/hoyer"])


def compute() -> dict:
    acts = get_eval_batch()
    rows = {"mixed": [], "vanilla": []}
    for kind, bottleneck in (("mixed", 8), ("vanilla", 2)):
        for h in HOYERS:
            try:
                ae = load_ae(kind=kind, expansion=16, bottleneck=bottleneck,
                             hoyer=h, tag="hsweep")
            except FileNotFoundError:
                continue
            mse, hoyer_d = _eval(ae, acts)
            rows[kind].append({"alpha": h, "mse": mse, "hoyer": hoyer_d})
            del ae
            torch.cuda.empty_cache()
    return {k: pl.DataFrame(v) for k, v in rows.items()}


def render(data: dict):
    fig = go.Figure()
    for kind in ("mixed", "vanilla"):
        df = data[kind].sort("alpha").to_pandas()
        fig.add_trace(go.Scatter(
            x=df["hoyer"], y=df["mse"],
            mode="lines+markers+text",
            name=kind,
            line=dict(color=COLORS[kind], width=2),
            marker=dict(size=8, color=COLORS[kind]),
            text=[f"α={a:g}" for a in df["alpha"]],
            textposition="top right" if kind == "mixed" else "bottom left",
            textfont=dict(size=9, color=COLORS[kind]),
        ))
    fig.update_xaxes(title="<b>Hoyer density</b> (←  sparser   denser  →)",
                     gridcolor=GRID, range=[0, 1.02])
    fig.update_yaxes(title="<b>MSE</b>", gridcolor=GRID)
    fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    return style(fig, width=720, height=480, showlegend=True)
