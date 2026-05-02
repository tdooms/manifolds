"""Cross-α similarity heatmaps. Both metrics use the per-composite cross-Gram
``F[k,k'] = ⟨B_k_a, B_k'_b⟩_F`` (one quimb contraction; see analysis.similarity.cross).

* **Frobenius**: ``2·‖F_ab‖_F / (‖F_aa‖_F + ‖F_bb‖_F)`` — Hilbert–Schmidt-norm cosine
  of the cross-Gram. Permutation-invariant (no alignment needed) and avoids the linear
  cancellation that kills the summed-operator variant when composites are signed.
* **Hungarian** (paper, per-feature): composites pre-aligned via one-to-one bipartite
  matching on the cross-Gram, restricted to the top-K composites by norm.
  Numerator ``2·Σ_k F_ab[k, π*(k)]`` (matched entries don't cancel — π* picks them
  by sign), denominator ``Σ_k ‖B_k‖²_F + Σ_k ‖B'_k‖²_F`` over the same top-K subset.
"""
from itertools import combinations

import plotly.graph_objects as go
import torch
from plotly.subplots import make_subplots
from scipy.optimize import linear_sum_assignment
from tqdm import tqdm

from analysis.similarity import cross
from autoencoders import WEIGHTS
from autoencoders.base import Config
from figures._constants import COLORS, DISPLAY_NAMES, GRID, style
from figures._eval import MODEL_NAME, load_ae

# Per-kind colorscales: white → kind-color. Each panel gets its own to disambiguate
# vanilla / mixed / dense at a glance and drop the redundant colorbar.
_KIND_PALETTE = {kind: [(0.0, "#F5F7FA"), (1.0, COLORS[kind])]
                 for kind in ("vanilla", "mixed", "dense")}

HOYERS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
TOPK = 1024                                                                 # restrict Hungarian (O(K³)) to the strongest composites


@torch.no_grad()
def _matrices(aes) -> tuple[torch.Tensor, torch.Tensor]:
    """(frob, hung) similarity matrices. One cross-Gram per pair.

    Frobenius: ``2‖F_ab‖_F / (‖F_aa‖_F + ‖F_bb‖_F)`` — Hilbert–Schmidt cosine,
    permutation-invariant, no signed-cancellation.
    Hungarian: paper-style on the top-K subset by composite norm (linear_sum_assignment
    is O(K³); restricting to active composites keeps it tractable)."""
    n = len(aes)
    self_hs, self_tr_top, tops = [], [], []
    for ae in tqdm(aes, desc="self"):
        s = cross(ae, ae, ma="a", mb="a2").float()
        self_hs.append(s.norm().item())                                     # ‖F_aa‖_F (Hilbert–Schmidt)
        diag = s.diag()
        top = diag.argsort(descending=True)[:TOPK]
        self_tr_top.append(diag[top].sum().item())                          # tr(F_aa) on top-K
        tops.append(top)
        del s, diag
    torch.cuda.empty_cache()
    self_hs = torch.tensor(self_hs)
    self_tr_top = torch.tensor(self_tr_top)

    frob, hung = torch.eye(n), torch.eye(n)
    for i, j in tqdm(list(combinations(range(n), 2)), desc="cross"):
        f = cross(aes[i], aes[j]).float()
        frob[i, j] = frob[j, i] = 2 * f.norm() / (self_hs[i] + self_hs[j])
        sub = f[tops[i]][:, tops[j]].cpu().numpy()
        row, col = linear_sum_assignment(sub, maximize=True)
        hung[i, j] = hung[j, i] = 2 * sub[row, col].sum() / (self_tr_top[i] + self_tr_top[j])
    return frob, hung


def _exists(*, kind: str, bottleneck: int, hoyer: float, tag: str) -> bool:
    name = Config(kind=kind, layer=18, expansion=16, bottleneck=bottleneck,
                  hoyer=hoyer, tags=(tag,)).name
    return (WEIGHTS / MODEL_NAME.lower().split("/")[-1] / name / "model.safetensors").exists()


def _load_kind(kind: str, bottleneck: int) -> tuple[list, list]:
    # Mixed gets the 2× (2048-step) checkpoints; vanilla saturates at 1024 steps so
    # uses the original `hsweep` tag.
    tag = "hsweep2x" if kind == "mixed" else "hsweep"
    aes, alphas = [], []
    for h in HOYERS:
        if not _exists(kind=kind, bottleneck=bottleneck, hoyer=h, tag=tag):
            continue
        aes.append(load_ae(kind=kind, expansion=16, bottleneck=bottleneck, hoyer=h, tag=tag))
        alphas.append(f"{h:g}")
    # Uninit baseline: instantiate fresh with the same Config as the first trained AE,
    # match device/dtype. Prepended at index 0 → α-strip ["init", 0.0, 0.1, …, 1.0].
    proto = aes[0]
    fresh = type(proto)(proto.config).to(proto.left.weight.device,
                                          dtype=proto.left.weight.dtype)
    return [fresh, *aes], ["init", *alphas]


def compute() -> dict:
    out = {}
    for kind, b in (("vanilla", 2), ("mixed", 8), ("dense", 8)):
        aes, alphas = _load_kind(kind, b)
        out[f"{kind}_alphas"] = alphas
        out[f"{kind}_tensor"], out[f"{kind}_hung"] = _matrices(aes)
        for ae in aes:
            del ae
        torch.cuda.empty_cache()
    return out


def _heat(z, alphas, *, kind: str):
    return go.Heatmap(
        z=z, x=alphas, y=alphas,
        colorscale=_KIND_PALETTE[kind], zmin=0.0, zmax=1.0, showscale=False,
        hovertemplate="α=%{x} ↔ α=%{y}<br>sim=%{z:.3f}<extra></extra>",
    )


def _off_diag_mean(z) -> float:
    """Mean over the trained-block off-diagonal: skip uninit row/col (index 0) and the
    self-similarity diagonal."""
    trained = z[1:, 1:]
    n = trained.shape[0]
    return float((trained.sum() - trained.diagonal().sum()) / (n * n - n))


def render(data: dict):
    # 2 rows (metric: Frobenius, Hungarian) × n_kinds cols. Per-cell multi-line title
    # carries the kind+metric label and the off-diag mean — no column_titles / row_titles.
    kinds = [k for k in ("dense", "mixed", "vanilla") if f"{k}_tensor" in data]
    n_kinds = len(kinds)
    cells = [(kind, metric, r, c)
             for r, metric in enumerate(("tensor", "hung"), start=1)
             for c, kind in enumerate(kinds, start=1)]
    titles = [
        f"<b>{DISPLAY_NAMES[kind].capitalize()} · "
        f"{'Frobenius' if metric == 'tensor' else 'Hungarian'}</b>"
        f"<br><span style='font-size:11px;color:#666'>"
        f"⟨off-diag⟩ = {100 * _off_diag_mean(data[f'{kind}_{metric}'].cpu().numpy()):.0f}%</span>"
        for kind, metric, _, _ in cells
    ]
    fig = make_subplots(rows=2, cols=n_kinds,
                        horizontal_spacing=0.04, vertical_spacing=0.04,
                        subplot_titles=titles)

    arrow_font = dict(size=10, color="#666", weight=400)
    for kind, metric, r, c in cells:
        z = data[f"{kind}_{metric}"].cpu().numpy()
        n = z.shape[0]                                                      # 12 (1 uninit + 11 α)
        ax = (r - 1) * n_kinds + c                                          # plotly axis index, row-major
        fig.add_trace(_heat(z, data[f"{kind}_alphas"], kind=kind), row=r, col=c)
        fig.update_xaxes(title=None, row=r, col=c, gridcolor=GRID,
                         showticklabels=False, ticks="", showline=False, constrain="domain")
        fig.update_yaxes(title=dict(text="(←  sparser   denser  →)" if c == 1 else "",
                                    font=arrow_font),
                         row=r, col=c, gridcolor=GRID, autorange="reversed",
                         showticklabels=False, ticks="", showline=False,
                         scaleanchor=f"x{ax}", scaleratio=1, constrain="domain")
        sep = dict(color="#282828", width=2)
        fig.add_shape(type="line", xref=f"x{ax}", yref=f"y{ax}",
                      x0=0.5, x1=0.5, y0=-0.5, y1=n - 0.5, line=sep)
        fig.add_shape(type="line", xref=f"x{ax}", yref=f"y{ax}",
                      x0=-0.5, x1=n - 0.5, y0=0.5, y1=0.5, line=sep)

    for ann in fig["layout"]["annotations"]:
        ann["font"] = dict(size=13, color="#282828", weight=500)            # main title -1pt; <span> overrides for subtitle
        ann["y"] = ann["y"] - 0.022                                         # off-diag subtitle needs ~3px clearance above heatmap top
    width = 240 * n_kinds
    fig = style(fig, width=width, height=510)
    fig.update_layout(margin=dict(t=30, b=0, l=10, r=10))                   # zero-bottom; top tall enough to clear cap-height + breathing
    return fig
