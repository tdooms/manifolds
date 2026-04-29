"""Figure 0 — headline manifold visualisation.

2×2 grid of 4 selected composites' 3D scatter projections, drawn from the per-composite
manifold feathers produced by ``uv run render``. Points are coloured by intensity,
axes hidden, no per-panel legend.

The four composite IDs are picked from the rendered ``index.json`` (sorted by some
criterion — currently top-eff-rank, which tends to flag the most structured manifolds).
The user may override ``IDS`` with hand-picked composites that show clean conceptual
clusters; final annotations (labelled tokens) are added in post.

Source render directory ``SOURCE`` defaults to the longest existing render. Switch to
the production checkpoint's render once it's been generated with ``+limit=N``.
"""
import json
import pathlib

import numpy as np
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from figures._constants import FONT, SEQUENTIAL

SOURCE = pathlib.Path("artifacts/manifolds/qwen3.5-0.8b/mixed-v2-l18-x16-b8-h3e-1-verify")
N_PANELS = 4                                                                # 2×2 grid


def _pick_ids(source: pathlib.Path, n: int = N_PANELS) -> list[int]:
    """Top-N composite IDs by ``eff_rank`` (proxy for "interestingly multi-axial")."""
    ix = json.loads((source / "index.json").read_text())
    eff = sorted(ix["eff_rank"].items(), key=lambda kv: -float(kv[1]))
    return [int(k) for k, _ in eff[:n]]


def compute() -> dict:
    ids = _pick_ids(SOURCE)
    out: dict = {"ids": ids}
    for cid in ids:
        df = pl.read_ipc(SOURCE / f"composite_{cid:05d}.feather")
        # x, y, z stored as int16 in [-32767, 32767]; map to floats in roughly [-1, 1].
        out[f"c{cid}"] = pl.DataFrame({
            "x": df["x"].to_numpy().astype(np.float32) / 32767.0,
            "y": df["y"].to_numpy().astype(np.float32) / 32767.0,
            "z": df["z"].to_numpy().astype(np.float32) / 32767.0,
            "intensity": df["intensity"].to_numpy().astype(np.float32) / 255.0,
        })
    return out


def render(data: dict):
    ids = data["ids"]
    fig = make_subplots(
        rows=2, cols=2, horizontal_spacing=0.02, vertical_spacing=0.04,
        specs=[[{"type": "scene"}, {"type": "scene"}],
               [{"type": "scene"}, {"type": "scene"}]],
        subplot_titles=[f"<b>composite {cid}</b>" for cid in ids],
    )
    for i, cid in enumerate(ids):
        df = data[f"c{cid}"]
        row, col = i // 2 + 1, i % 2 + 1
        fig.add_trace(go.Scatter3d(
            x=df["x"], y=df["y"], z=df["z"], mode="markers",
            marker=dict(size=2, color=df["intensity"].to_list(),
                        colorscale=SEQUENTIAL, opacity=0.65, showscale=False),
            hoverinfo="skip", showlegend=False,
        ), row=row, col=col)

    for i in range(N_PANELS):
        scene = "scene" if i == 0 else f"scene{i + 1}"
        fig.update_layout(**{scene: dict(
            xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False),
            aspectmode="data", camera=dict(eye=dict(x=1.3, y=1.3, z=0.9)),
        )})
    fig.update_layout(font=FONT, paper_bgcolor="white",
                      margin=dict(l=0, r=0, t=30, b=0), width=900, height=720,
                      showlegend=False)
    fig.update_annotations(font_size=12)
    return fig
