"""Figure 1 — three quadratic features as sums of single-composite features.

Every panel is a polynomial of degree ≤ 2 — exactly what one bilinear-AE
composite produces (``xᵀBx`` plus an optional bias). The composition operator
is plain addition (sum of quadratics is itself a quadratic), so the result on
the *left* of each row is itself a single AE-representable feature.

Layout: ``[result] = [component₁] + [component₂]``.

Row 1 — **circle** = ``x²`` + ``y²``.
   Two rank-1 axis-aligned stripes summed into the isotropic basin.

Row 2 — **shifted circle** = ``(x² + y²)`` + ``γ·x``.
   Circle plus a linear-x ridge (the ridge is exactly an AE bias term). Sum:
   the basin translates left, but stays a circle / ellipse. Not a moon — a
   moon (crescent with non-convex boundary) is degree > 2 and isn't
   representable as a single AE composite, so the honest name is just
   "shifted circle".

Row 3 — **saddle** = ``(x² + y²)`` + ``2·(x² − y²) = 3x² − y²``.
   Circle plus a doubled "cone" (the saddle ``x² − y²``, weighted by 2 so the
   ``y²`` coefficient flips negative). Result: an indefinite quadratic whose
   zero level set is the cross at 60° — the lines ``y = ±√3·x``.

Render: smooth HSLuv diverging palette with per-row symmetric colour clipping;
thin dark contour at ``f = 0`` marking each panel's zero-level set.
"""
import plotly.graph_objects as go
import torch
from plotly.subplots import make_subplots

from figures._constants import FONT, SMOOTH_DIVERGING

GRID_N, LIM = 320, 2.0
GAMMA = 2.0                                                                 # ridge strength (row 2)
ALPHA = 2.0                                                                 # cone weight (row 3)


def _grid(coords: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.meshgrid(coords, coords, indexing="xy")


def _x_sq(c):
    x, _y = _grid(c)
    return x.pow(2)


def _y_sq(c):
    _x, y = _grid(c)
    return y.pow(2)


def _circle(c):
    return _x_sq(c) + _y_sq(c)


def _ridge(c):
    x, _y = _grid(c)
    return GAMMA * x


def _shifted_circle(c):
    return _circle(c) + _ridge(c)


def _cone(c):
    x, y = _grid(c)
    return ALPHA * (x.pow(2) - y.pow(2))


def _saddle(c):
    return _circle(c) + _cone(c)


# (result_label, result_fn, c1_label, c1_fn, c2_label, c2_fn, zmax)
ROWS = [
    ("circle",          _circle,         "x²",     _x_sq,    "y²",         _y_sq,    4.0),
    ("shifted circle",  _shifted_circle, "x²+y²",  _circle,  "γ·x",        _ridge,   4.0),
    ("saddle",          _saddle,         "x²+y²",  _circle,  "2(x²−y²)",   _cone,    4.0),
]


def compute() -> dict:
    coords = torch.linspace(-LIM, LIM, GRID_N)
    energies: dict[str, torch.Tensor] = {}
    for result_label, result_fn, c1_label, c1_fn, c2_label, c2_fn, _zmax in ROWS:
        for label, fn in ((result_label, result_fn), (c1_label, c1_fn), (c2_label, c2_fn)):
            if label not in energies:
                energies[label] = fn(coords)
    return {"coords": coords, "energies": energies}


def render(data: dict):
    coords = data["coords"].numpy()
    titles = []
    for result_label, _rfn, c1_label, _c1fn, c2_label, _c2fn, _zmax in ROWS:
        titles.extend([f"<b>{result_label}</b>", "", f"<b>{c1_label}</b>", "", f"<b>{c2_label}</b>"])

    fig = make_subplots(
        rows=3, cols=5,
        column_widths=[0.25, 0.07, 0.25, 0.07, 0.25],
        horizontal_spacing=0.02, vertical_spacing=0.08,
        subplot_titles=titles,
    )

    heatmap_cols = (1, 3, 5)
    for r, (result_label, _rfn, c1_label, _c1fn, c2_label, _c2fn, zmax) in enumerate(ROWS):
        for col_idx, label in zip(heatmap_cols, (result_label, c1_label, c2_label)):
            grid_data = data["energies"][label].numpy()
            fig.add_trace(go.Heatmap(
                z=grid_data, x=coords, y=coords,
                colorscale=SMOOTH_DIVERGING, zmin=-zmax, zmax=zmax,
                showscale=False, hoverinfo="skip",
            ), row=r + 1, col=col_idx)
            fig.add_trace(go.Contour(
                z=grid_data, x=coords, y=coords,
                contours=dict(start=0.0, end=0.0, size=1.0, coloring="lines"),
                line=dict(color="#222", width=1.0),
                showscale=False, hoverinfo="skip", showlegend=False,
            ), row=r + 1, col=col_idx)
        for col_idx, sym in ((2, "="), (4, "+")):
            fig.add_trace(go.Scatter(
                x=[0], y=[0], mode="text", text=[sym],
                textfont=dict(size=36, color="#444"),
                showlegend=False, hoverinfo="skip",
            ), row=r + 1, col=col_idx)

    for r in range(1, 4):
        for c in range(1, 6):
            n = (r - 1) * 5 + c
            suffix = "" if n == 1 else str(n)
            if c in heatmap_cols:
                fig.update_xaxes(visible=False, range=[-LIM, LIM],
                                 scaleanchor=f"y{suffix}", scaleratio=1,
                                 constrain="domain", row=r, col=c)
                fig.update_yaxes(visible=False, range=[-LIM, LIM], row=r, col=c)
            else:
                fig.update_xaxes(visible=False, range=[-1, 1], row=r, col=c)
                fig.update_yaxes(visible=False, range=[-1, 1], row=r, col=c)

    fig.update_layout(font=FONT, plot_bgcolor="white", paper_bgcolor="white",
                      margin=dict(l=10, r=10, t=44, b=10),
                      width=1100, height=750, showlegend=False)
    fig.update_annotations(font_size=12)
    return fig
