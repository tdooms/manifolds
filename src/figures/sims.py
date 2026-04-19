"""Frobenius similarity sweep across (kind, alpha) pairs.

The sweep loads 11 autoencoders per kind from the public scope and contracts
their kernels pairwise (~4 minutes on a 4080). Results are cached as a single
``(kind, alpha, alpha)`` tensor and re-rendered instantly.
"""
import plotly.express as px
import torch

from itertools import product
from quimb.tensor import TensorNetwork
from tqdm import tqdm

from autoencoders import Autoencoder
from figures._constants import FONT


KINDS = ("vanilla", "mixed", "ordered", "combined")
N_ALPHAS = 11
MODEL = "Qwen/Qwen3-0.6B-Base"


def _overlap(bra: TensorNetwork, ket: TensorNetwork, kind: str) -> float:
    tn = bra.network("bra") | ket.network("ket")
    output_inds = ["h:bra", "h:ket"] if kind in ("mixed", "combined") else ["f:bra", "f:ket"]
    matrix = tn.contract(output_inds=output_inds, optimize="auto-hq").data
    return matrix.pow(2).mean().item()


def compute() -> dict:
    torch.set_grad_enabled(False)
    sims = []
    for kind in KINDS:
        coders = [
            Autoencoder.load(MODEL, kind, version=0, layer=18, expansion=16, alpha=i / 10, hf=True).cuda().half()
            for i in tqdm(range(N_ALPHAS), desc=f"{kind}: load")
        ]
        norms = torch.tensor(
            [_overlap(a, b, kind) for a, b in tqdm(list(product(coders, coders)), desc=f"{kind}: overlap")]
        ).reshape(N_ALPHAS, N_ALPHAS)
        sims.append((2 * norms.sqrt()) / (norms.diag().sqrt()[:, None] + norms.diag().sqrt()[None, :]))
    return {"sims": torch.stack(sims, dim=0)}


def render(data: dict):
    sims = data["sims"]
    names = [f"<b>{k.capitalize()}</b>" for k in KINDS]

    fig = px.imshow(
        sims.cpu(), color_continuous_scale="RdBu", color_continuous_midpoint=0.5,
        facet_col=0, width=1170, height=300,
    )
    fig.update_xaxes(showticklabels=False).update_yaxes(showticklabels=False)
    fig.for_each_annotation(lambda a: a.update(text=names[int(a.text.split("=")[-1])], font_size=16))
    fig.update_layout(showlegend=False, margin=dict(l=30, r=10, t=22, b=15), font=FONT)

    _add_axis_arrow(fig, x=-0.01, y=0.04, ay=-150)
    _add_axis_arrow(fig, x=-0.01, y=0.96, ay=150)
    _add_axis_label(fig, "<b>dense</b>", x=-0.032, y=0.93, angle=-90)
    _add_axis_label(fig, "<b>sparse</b>", x=-0.032, y=0.07, angle=-90)

    for start, end in [(0, 0.235), (0.255, 0.49), (0.51, 0.745), (0.765, 1.0)]:
        _add_axis_arrow(fig, x=start, y=0.015, ax=150)
        _add_axis_arrow(fig, x=end,   y=0.015, ax=-150)
        _add_axis_label(fig, "<b>dense</b>",  x=start + 0.03, y=-0.06)
        _add_axis_label(fig, "<b>sparse</b>", x=end   - 0.03, y=-0.06)
    return fig


def _add_axis_arrow(fig, *, x, y, ax=0, ay=0):
    fig.add_annotation(
        x=x, y=y, xref="paper", yref="paper",
        showarrow=True, ax=ax, ay=ay, axref="pixel", ayref="pixel",
        arrowhead=2, arrowsize=1, arrowwidth=2, arrowcolor="#282828",
    )


def _add_axis_label(fig, text, *, x, y, angle=0):
    fig.add_annotation(
        text=text, x=x, y=y, xref="paper", yref="paper",
        showarrow=False, font=dict(size=14), textangle=angle, xanchor="center",
    )
