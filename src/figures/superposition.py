"""2-D superposition diagram (illustrative; no model loading)."""
import plotly.graph_objects as go
import torch


def compute() -> dict:
    n, lims = 400, 2.0
    xs = ys = torch.linspace(-lims, lims, n)
    X, Y = torch.meshgrid(xs, ys, indexing="ij")
    den = X**2 + Y**2 + 0.001
    return {
        "xs": xs,
        "ys": ys,
        "F1": (0.01 * X**2 + 0.40 * X * Y + 0.98 * Y**2) / den,
        "F2": (0.69 * X**2 - 0.69 * X * Y + 0.69 * Y**2) / den,
        "F3": (0.95 * X**2 + 0.50 * X * Y) / den,
    }


COLOURS = ("#1f77b4", "#d62728", "#2ca02c")


def _add_region(fig, xs, ys, F, colour):
    fig.add_trace(go.Heatmap(
        x=xs.numpy(), y=ys.numpy(), z=(F > 1).to(torch.float32).numpy().T,
        colorscale=[[0, "rgba(0,0,0,0)"], [1, colour]],
        showscale=False, opacity=0.28, hoverinfo="skip", zmin=0, zmax=1,
    ))
    fig.add_trace(go.Contour(
        x=xs.numpy(), y=ys.numpy(), z=F.numpy().T,
        contours=dict(start=1, end=1, size=1, coloring="lines"),
        colorscale=[[0, colour], [1, colour]],
        autocolorscale=False, showscale=False, line_width=2, hoverinfo="skip",
    ))


def render(data: dict):
    fig = go.Figure()
    for key, colour in zip(("F1", "F2", "F3"), COLOURS):
        _add_region(fig, data["xs"], data["ys"], data[key], colour)
    fig.update_layout(
        width=700, height=700, margin=dict(l=0, r=0, t=0, b=0),
        plot_bgcolor="white", paper_bgcolor="white", template=None,
    )
    fig.update_xaxes(visible=False, constrain="domain", scaleanchor="y", scaleratio=1)
    fig.update_yaxes(visible=False)
    return fig
