"""Implicit-surface diagram (illustrative; no model loading)."""
import plotly.graph_objects as go
import torch


def _grid(n: int, lims: float):
    xs = ys = zs = torch.linspace(-lims, lims, n)
    X, Y, Z = torch.meshgrid(xs, ys, zs, indexing="ij")
    return X, Y, Z


def compute() -> dict:
    n, lims = 128, 1.5
    X, Y, Z = _grid(n, lims)
    den = X**2 + Y**2 + Z**2 + 0.01
    return {
        "X": X, "Y": Y, "Z": Z,
        "F": (X**2 + Z**2) / den,
        "G": -(X**2 + Y**2 + Z**2 + X * Y - X * Z) / den,
    }


def _isosurface(X, Y, Z, value, **kwargs):
    return go.Isosurface(
        x=X.flatten().numpy(), y=Y.flatten().numpy(), z=Z.flatten().numpy(),
        value=value.flatten().numpy(),
        caps=dict(x_show=True, y_show=True, z_show=True),
        **kwargs,
    )


def render(data: dict):
    X, Y, Z, F, G = data["X"], data["Y"], data["Z"], data["F"], data["G"]

    fig = go.Figure([
        _isosurface(X, Y, Z, F, colorscale="Blues", isomin=0.95, isomax=1.0,  cmin=0.92, cmax=1.02),
        _isosurface(X, Y, Z, G, colorscale="Reds",  isomin=-0.3, isomax=0.0,  cmin=-0.31, cmax=-0.28),
    ])
    fig.update_layout(
        scene=dict(aspectmode="data", xaxis_visible=False, yaxis_visible=False, zaxis_visible=False),
        scene_camera=dict(eye=dict(x=1.1, y=1.1, z=0.7)),
        width=600, height=500, margin=dict(l=0, r=0, b=0, t=0),
    )
    fig.update_traces(showscale=False)
    return fig
