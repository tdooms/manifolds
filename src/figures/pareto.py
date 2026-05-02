"""Pareto frontier — reconstruction NMSE vs activation Hoyer density across the α-sweep.

For each (kind, α) hsweep checkpoint, evaluate ``loss_fn`` on the fixed eval batch and
read off ``train/mse`` and ``train/hoyer``. Three curves: identity (vanilla, no D),
sparse (mixed kind, sparsifier on), dense (mixed kind, sparsifier off). Lower-left is
better: sparser activations *and* lower recon error.

Mixed pulls the 2×-trained ``hsweep2x`` checkpoints; identity (=vanilla) and dense
use the standard 1024-step ``hsweep`` checkpoints.
"""
import plotly.graph_objects as go
import polars as pl
import torch
from torch.backends import opt_einsum

from autoencoders import WEIGHTS
from autoencoders.base import Config
from figures._constants import COLORS, DISPLAY_NAMES, GRID, style
from figures._eval import MODEL_NAME, get_eval_batch, load_ae

opt_einsum.strategy = "auto-hq"

HOYERS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)


@torch.no_grad()
def _eval(ae, acts) -> tuple[float, float]:
    _, m = ae.loss_fn(acts, torch.zeros((), device="cuda"))
    return float(m["train/mse"]), float(m["train/hoyer"])


def _exists(*, kind: str, bottleneck: int, hoyer: float, tag: str) -> bool:
    name = Config(kind=kind, layer=18, expansion=16, bottleneck=bottleneck,
                  hoyer=hoyer, tags=(tag,)).name
    return (WEIGHTS / MODEL_NAME.lower().split("/")[-1] / name / "model.safetensors").exists()


def compute() -> dict:
    acts = get_eval_batch()
    out: dict = {}
    for kind, bottleneck, tag in (
        ("vanilla", 2, "hsweep"),
        ("mixed",   8, "hsweep2x"),
        ("dense",   8, "hsweep"),
    ):
        rows = []
        for h in HOYERS:
            if not _exists(kind=kind, bottleneck=bottleneck, hoyer=h, tag=tag):
                continue
            ae = load_ae(kind=kind, expansion=16, bottleneck=bottleneck, hoyer=h, tag=tag)
            mse, hoyer_d = _eval(ae, acts)
            rows.append({"alpha": h, "mse": mse, "hoyer": hoyer_d})
        if rows:
            out[kind] = pl.DataFrame(rows)
    return out


def render(data: dict):
    fig = go.Figure()
    text_positions = {"vanilla": "top left", "mixed": "top right", "dense": "bottom left"}
    for kind in ("dense", "mixed", "vanilla"):
        if kind not in data:
            continue
        df = data[kind].sort("alpha")
        fig.add_trace(go.Scatter(
            x=df["hoyer"], y=df["mse"],
            mode="lines+markers+text",
            name=f"<b>{DISPLAY_NAMES[kind]}</b>",
            line=dict(color=COLORS[kind], width=2),
            marker=dict(size=8, color=COLORS[kind]),
            text=[f"α={a:g}" for a in df["alpha"]],
            textposition=text_positions[kind],
            textfont=dict(size=9, color=COLORS[kind]),
        ))
    fig.update_xaxes(title="<b>Hoyer density</b>  (←  sparser   denser  →)",
                     gridcolor=GRID, range=[0, 0.81])
    fig.update_yaxes(title="<b>NMSE</b>", gridcolor=GRID)
    fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02,
                                  xanchor="center", x=0.5))
    return style(fig, width=720, height=480, showlegend=True)
