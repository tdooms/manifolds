"""Cross-α similarity heatmaps — vanilla / mixed × Frobenius / Hungarian.

Both panels operate on the per-composite Frobenius cross-Gram
``F[k, k'] = ⟨B_k, B_{k'}⟩_F = tr(B_k · B_{k'})`` (pure weight, no data-aware Wick correction).

* **Frobenius cosine** (left): global subspace agreement,
  ``2·‖F_ab‖_F / (‖F_aa‖_F + ‖F_bb‖_F)``. Treats the cross-Gram as a single tensor;
  measures how aligned the two composite collections are in aggregate.
* **Hungarian** (right): mean matched Frobenius cosine, feature-by-feature.
  Build ``C[k,k'] = F[k,k'] / (‖B_k‖·‖B_{k'}‖)``, run one-to-one bipartite matching
  (linear sum assignment) maximising ``Σ C[k, π(k)]``, return ``(1/K) Σ C[k, π*(k)]``.
  Self is exactly 1 (identity matches diagonal, every entry = 1). Truncated to top-K
  composites by ‖B_k‖²_F so 11×12/2 pairs land in minutes.

Layout: 2 rows (kind) × 2 cols (metric) sharing one colourscale.
"""
import plotly.graph_objects as go
import torch
from plotly.subplots import make_subplots
from scipy.optimize import linear_sum_assignment

from analysis.similarity import frobenius, pairwise_similarity
from figures._constants import GRID, SIMILARITY, style
from figures._eval import load_ae

HOYERS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
TOPK = 1024                                                                 # composites kept per AE for Hungarian


@torch.no_grad()
def _hungarian_matrix(aes) -> torch.Tensor:
    """Mean matched Frobenius cosine across pairs, restricted to top-K composites by norm.

    Per pair (a, b): cosine matrix ``C[k,k'] = ⟨B_k, B_{k'}⟩_F / (‖B_k‖·‖B_{k'}‖)`` on
    the top-K composites of each AE, Hungarian-matched (one-to-one), score is the mean
    of the matched cosines. Self is exactly 1 by construction.
    """
    n = len(aes)
    selfs = [frobenius(ae, ae) for ae in aes]
    norms = [s.diag().clamp_min(1e-12).sqrt() for s in selfs]                  # ‖B_k‖_F
    tops = [nrm.argsort(descending=True)[:TOPK] for nrm in norms]

    sims = torch.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            cross = frobenius(aes[i], aes[j])[tops[i]][:, tops[j]]
            denom = norms[i][tops[i]][:, None] * norms[j][tops[j]][None, :]
            cos = (cross / denom).float().cpu().numpy()
            row, col = linear_sum_assignment(cos, maximize=True)
            sims[i, j] = sims[j, i] = float(cos[row, col].mean())
    return sims


def _load_kind(kind: str, bottleneck: int) -> tuple[list, list[float]]:
    aes, alphas = [], []
    for h in HOYERS:
        try:
            aes.append(load_ae(kind=kind, expansion=16, bottleneck=bottleneck,
                               hoyer=h, tag="hsweep"))
            alphas.append(h)
        except FileNotFoundError:
            pass
    return aes, alphas


def compute() -> dict:
    out = {}
    for kind, b in (("vanilla", 2), ("mixed", 8)):
        aes, alphas = _load_kind(kind, b)
        out[f"{kind}_alphas"] = alphas
        out[f"{kind}_tensor"] = pairwise_similarity(aes, inner=frobenius)
        out[f"{kind}_hung"] = _hungarian_matrix(aes)
        for ae in aes:
            del ae
        torch.cuda.empty_cache()
    return out


def _heat(z, alphas, *, showscale=False):
    return go.Heatmap(
        z=z, x=[f"{a:g}" for a in alphas], y=[f"{a:g}" for a in alphas],
        colorscale=SIMILARITY, zmin=0.0, zmax=1.0,
        showscale=showscale,
        colorbar=dict(thickness=10, len=0.85, x=1.02, tickfont=dict(size=10)),
        hovertemplate="α=%{x} ↔ α=%{y}<br>sim=%{z:.3f}<extra></extra>",
    )


def render(data: dict):
    fig = make_subplots(
        rows=1, cols=4, horizontal_spacing=0.04,
        subplot_titles=[
            "<b>Vanilla · Frobenius</b>", "<b>Vanilla · Hungarian</b>",
            "<b>Mixed · Frobenius</b>",   "<b>Mixed · Hungarian</b>",
        ],
        shared_yaxes=True,
    )

    cells = [
        ("vanilla", "tensor", 1),
        ("vanilla", "hung",   2),
        ("mixed",   "tensor", 3),
        ("mixed",   "hung",   4),
    ]
    for kind, metric, c in cells:
        z = data[f"{kind}_{metric}"].cpu().numpy()
        fig.add_trace(_heat(z, data[f"{kind}_alphas"], showscale=(c == 4)),
                      row=1, col=c)
        # X: α 0 → 1 left-to-right; left end is dense (no penalty), right end is sparse.
        fig.update_xaxes(title="(←  denser   sparser  →)", row=1, col=c, gridcolor=GRID,
                         showticklabels=False, ticks="", showline=False, scaleanchor=None)
        # Y: same α-sweep but reversed (α=0 at top, α=1 at bottom). Rotated -90°, the
        # title reads bottom→top, so the words/arrows are mirrored vs. the X-axis.
        fig.update_yaxes(title="(←  sparser   denser  →)" if c == 1 else None,
                         row=1, col=c, gridcolor=GRID, autorange="reversed",
                         showticklabels=False, ticks="", showline=False, scaleanchor=None)

    for ann in fig["layout"]["annotations"]:
        ann["font"] = dict(size=13, color="#282828")
    fig = style(fig, width=1200, height=340)
    fig.update_layout(margin=dict(t=46, b=10, l=10, r=10))                  # override style()'s tight top for subplot titles
    return fig
