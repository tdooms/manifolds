"""Figure 1 — composite quadric energy landscapes.

Three real composites from the production AE, each rendered as a 2D energy heatmap on
its top-two eigenvector plane: ``f(u, v) = λ₁ u² + λ₂ v²``. The eigenvalues come
straight from the saved manifold metadata (no synthetic offsets, no ReLU mask), so
each panel is exactly what the AE's ``B_k`` does to inputs in that 2D plane.

Panels are picked to span the three signatures a rank-2 quadric can have:

* **Positive definite** (both top eigvals positive)  → ellipse
* **Indefinite** (top two opposite signs)            → saddle / hyperbola
* **Negative definite** (both top eigvals negative)  → ellipse with inverted sign

Together these are the geometric "alphabet" the AE builds manifolds out of — every
composite reduces to one of these three shapes in its dominant 2D subspace.
"""
import json
import pathlib

import plotly.graph_objects as go
import torch
from plotly.subplots import make_subplots

from figures._constants import COLORS, FONT, SEQUENTIAL

SOURCE = pathlib.Path("artifacts/manifolds/qwen3.5-0.8b/mixed-v2-l18-x16-b8-h3e-1-verify")
GRID_N, LIM = 320, 1.6


def _signature(eigs: list[float]) -> tuple[float, float]:
    """Return the two largest-|λ| eigenvalues, signed."""
    sorted_by_mag = sorted(eigs, key=abs, reverse=True)
    return float(sorted_by_mag[0]), float(sorted_by_mag[1])


def _pick_three(source: pathlib.Path) -> list[tuple[int, float, float]]:
    """One composite each for ``(+,+)``, ``(+,−)``, ``(−,−)`` signatures of the top
    two |λ| eigenvalues. Picked deterministically by largest |λ₁| within each class."""
    cands: dict[str, list[tuple[int, float, float]]] = {"pp": [], "pn": [], "nn": []}
    for path in sorted(source.glob("composite_*.json")):
        meta = json.loads(path.read_text())
        l1, l2 = _signature(meta["eigvals"])
        sig = ("p" if l1 > 0 else "n") + ("p" if l2 > 0 else "n")
        if sig in cands:
            cands[sig].append((meta["composite_id"], l1, l2))
    return [max(cands[s], key=lambda t: abs(t[1])) for s in ("pp", "pn", "nn") if cands[s]]


def compute() -> dict:
    picks = _pick_three(SOURCE)
    coords = torch.linspace(-LIM, LIM, GRID_N)
    U, V = torch.meshgrid(coords, coords, indexing="ij")
    out: dict = {"coords": coords, "picks": [list(p) for p in picks]}
    for cid, l1, l2 in picks:
        out[f"E_{cid}"] = l1 * U.pow(2) + l2 * V.pow(2)
    return out


def render(data: dict):
    coords = data["coords"].numpy()
    picks = [(int(c), float(a), float(b)) for c, a, b in data["picks"]]

    titles = []
    for cid, l1, l2 in picks:
        sig = "+,+" if l1 > 0 and l2 > 0 else "+,−" if l1 > 0 and l2 < 0 else "−,−"
        titles.append(f"<b>composite {cid}</b>  ({sig})  λ₁={l1:+.2f}  λ₂={l2:+.2f}")

    fig = make_subplots(rows=1, cols=len(picks), horizontal_spacing=0.04, subplot_titles=titles)
    zmax = max(abs(float(data[f"E_{cid}"].abs().max())) for cid, _, _ in picks)

    for i, (cid, _, _) in enumerate(picks):
        E = data[f"E_{cid}"].numpy()
        fig.add_trace(go.Heatmap(z=E, x=coords, y=coords, colorscale=SEQUENTIAL,
                                 zmin=-zmax, zmax=zmax, showscale=False, hoverinfo="skip"),
                      row=1, col=i + 1)
        fig.add_trace(go.Contour(z=E, x=coords, y=coords,
                                 contours=dict(start=zmax * 0.4, end=zmax * 0.4, size=1, coloring="lines"),
                                 line=dict(color=COLORS["mixed"], width=1.5),
                                 showscale=False, hoverinfo="skip", showlegend=False),
                      row=1, col=i + 1)

    for c in range(1, len(picks) + 1):
        fig.update_xaxes(visible=False, scaleanchor=f"y{c if c > 1 else ''}",
                         scaleratio=1, constrain="domain", row=1, col=c)
        fig.update_yaxes(visible=False, row=1, col=c)
    fig.update_layout(font=FONT, plot_bgcolor="white", paper_bgcolor="white",
                      margin=dict(l=10, r=10, t=44, b=10),
                      width=900, height=320, showlegend=False)
    fig.update_annotations(font_size=12)
    return fig
