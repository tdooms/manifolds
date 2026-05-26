"""Tutorial-side 3D scatter — Python analogue of the frontend dashboard's
per-composite view. Used by ``tutorials/*.ipynb``."""
import plotly.colors as pc
import plotly.graph_objects as go
import torch

from bae.figures.theme import INK


def manifold_scatter(xyz, h_abs, labels: list[str | int], *, origin=None, title="",
                     palette=None, threshold=0.15, n_samples=None, height=600):
    """3D scatter of inputs in a latent's top-3 eigenspace. Points with
    ``|h| > threshold · max(|h|)`` take their class colour; quiescent points
    fade to light gray. A black ball at ``origin`` marks input-space zero;
    scene axes are hidden.

    When ``n_samples`` is set and the input is larger, draws a weighted-
    multinomial subsample biased by ``|h|`` — same idea as the A-ES
    reservoir in :func:`analysis.manifold.sample` but in-memory. ``xyz`` /
    ``h_abs`` are torch tensors; ``labels`` is a Python list of class
    names/ids, one per row of ``xyz``."""
    xyz, h_abs = xyz.cpu(), h_abs.cpu()

    if n_samples is not None and xyz.shape[0] > n_samples:
        sel = torch.multinomial(h_abs.clamp_min(1e-6), n_samples, replacement=False)
        xyz, h_abs = xyz[sel], h_abs[sel]
        labels = [labels[i] for i in sel.tolist()]

    palette = palette or pc.qualitative.D3                                  # tab10-style, hex-only
    classes = sorted(set(labels))
    class_idx = torch.tensor([classes.index(c) for c in labels])

    fires = h_abs > threshold * h_abs.max()
    quiet = ~fires

    traces = [go.Scatter3d(
        x=xyz[quiet, 0], y=xyz[quiet, 1], z=xyz[quiet, 2], mode="markers",
        marker={"size": 2.5, "color": "#e5e5e5", "opacity": 0.35},
        showlegend=False, hoverinfo="skip",
    )]
    for i, cls in enumerate(classes):
        m = fires & (class_idx == i)
        r, g, b = pc.hex_to_rgb(palette[i % len(palette)])
        traces.append(go.Scatter3d(
            x=xyz[m, 0], y=xyz[m, 1], z=xyz[m, 2], mode="markers",
            marker={"size": 5, "color": f"rgb({r},{g},{b})", "opacity": 1.0,    # opaque: 3D depth buffer orders classes
                    "line": {"width": 0}},
            name=str(cls), hovertemplate=f"{cls}<extra></extra>",
        ))
    if origin is not None:
        traces.append(go.Scatter3d(
            x=[float(origin[0])], y=[float(origin[1])], z=[float(origin[2])],
            mode="markers", marker={"size": 8, "color": INK},
            showlegend=False, hovertemplate="origin<extra></extra>",
        ))

    return go.Figure(traces).update_layout(
        height=height, margin={"l": 0, "r": 0, "t": 32 if title else 0, "b": 0}, title=title,
        legend={"orientation": "h", "yanchor": "bottom", "y": -0.05,
                "xanchor": "center", "x": 0.5, "itemsizing": "constant"},
        scene={"xaxis": {"visible": False}, "yaxis": {"visible": False},
               "zaxis": {"visible": False}, "bgcolor": "white"},
    )
