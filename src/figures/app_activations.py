"""Appendix figure — feature activation magnitudes for a single token.

Histogram of ``|f_j|`` for one specific token of the production AE (α=0.3). Shows the
raw distribution: most features fire weakly, a long tail goes large. Lets the reader
decide what "active" means rather than picking a threshold for them.
"""
import plotly.graph_objects as go
import torch

from figures._constants import COLORS, GRID, style
from figures._eval import get_eval_batch, load_mixed

TOKEN_IDX = 0                                                               # which token of the eval batch


def compute() -> dict:
    ae = load_mixed(expansion=16, bottleneck=8, hoyer=0.3)
    acts = get_eval_batch()
    with torch.no_grad():
        f = ae.left(acts[TOKEN_IDX:TOKEN_IDX + 1]) * ae.right(acts[TOKEN_IDX:TOKEN_IDX + 1])
    return {"f": f.flatten().abs().float().cpu()}


def render(data: dict):
    f = data["f"].numpy()
    fig = go.Figure(go.Histogram(x=f, marker_color=COLORS["mixed"], nbinsx=80))
    fig.update_xaxes(title="<b>|f_j|</b>", gridcolor=GRID)
    fig.update_yaxes(title="<b>features</b>", type="log", gridcolor=GRID)
    return style(fig, width=600, height=320)
