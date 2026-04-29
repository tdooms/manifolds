"""Figure 3 — cross-α similarity, two metrics side-by-side. The two panels answer
different questions and intentionally use different inner products:

* Left: **Tensor similarity** — global cosine on the Wick-corrected ``gram`` kernel,
  ``2‖K_ij‖_F / (‖K_ii‖_F + ‖K_jj‖_F)``. Asks "do these AEs have the same data-aware
  reconstruction map?" Always 1 on the diagonal.
* Right: **Hungarian similarity** — fraction of *Frobenius* cross-kernel mass on the
  best one-to-one composite matching, ``‖F_matched‖_F / ‖forms‖_F``. Asks "do these AEs
  have the same individual composites up to a permutation?" Uses **plain Frobenius**
  because the trace term in ``gram`` (``tr(B_i)·tr(B_j)`` outer product) makes the
  kernel rank-1-dominated and obscures the per-composite identity structure.
  Computed on the **top-1024 composites by ‖B_k‖²_F** of each AE so the 55-pair grid
  completes in minutes; the long importance tail makes truncation faithful.

Both metrics terminate in a single ``sqrt`` so the units are linear-norm, not squared.
"""
import plotly.express as px
import torch
from plotly.subplots import make_subplots
from scipy.optimize import linear_sum_assignment

from analysis.similarity import frobenius, gram, pairwise_similarity
from figures._constants import FONT, SEQUENTIAL, style
from figures._eval import load_mixed

HOYERS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
TOPK = 1024                                                                 # composites kept per AE for Hungarian


@torch.no_grad()
def _top_indices(self_K: torch.Tensor, k: int) -> torch.Tensor:
    """Indices of the top-k composites by diagonal of the self-Gram (``‖B_k‖²_F`` for
    Frobenius, or the Wick-corrected analogue for ``gram``)."""
    return self_K.diag().argsort(descending=True)[:k]


@torch.no_grad()
def _hungarian_matrix(aes, *, inner=frobenius) -> torch.Tensor:
    """Pairwise Hungarian similarity on the top-K subset. Uses **plain Frobenius**
    because the matched-mass fraction with ``gram`` is dominated by the rank-1 trace
    outer product and stops reflecting per-composite identity. Caches the self-Gram +
    top-K indices per AE to amortise across the upper-triangular sweep.

    Assignment maximises ``Σ gram[k, π(k)]²`` — the same quantity that ends up in the
    numerator of the reported ``√(Σ M²_matched / Σ M²)``. Using ``|gram|`` instead would
    optimise a different objective from the one we score against.
    """
    n = len(aes)
    selfs = [inner(ae, ae) for ae in aes]
    tops = [_top_indices(K, TOPK) for K in selfs]

    sims = torch.eye(n)
    for i in range(n):
        # Diagonal: matched-mass fraction is *not* 1 unless the self-Gram is itself
        # diagonal-dominant on the top-K subset; record the honest value so the panel
        # stays comparable across pairs (rather than special-casing the diagonal to 1).
        gram_diag_sq = selfs[i][tops[i]][:, tops[i]].pow(2).float().cpu().numpy()
        row, col = linear_sum_assignment(gram_diag_sq, maximize=True)
        sims[i, i] = float(gram_diag_sq[row, col].sum() / gram_diag_sq.sum()) ** 0.5

        for j in range(i + 1, n):
            gram_sq = inner(aes[i], aes[j])[tops[i]][:, tops[j]].pow(2).float().cpu().numpy()
            row, col = linear_sum_assignment(gram_sq, maximize=True)
            sims[i, j] = sims[j, i] = float(gram_sq[row, col].sum() / gram_sq.sum()) ** 0.5
    return sims


def compute() -> dict:
    aes, existing = [], []
    for h in HOYERS:
        try:
            aes.append(load_mixed(expansion=16, bottleneck=8, hoyer=h, tag="hsweep"))
            existing.append(h)
        except FileNotFoundError:
            pass
    return {
        "labels": [f"α={h:g}" for h in existing],
        # Wick-corrected (paper §4.3 + Eq. 6 with the input-shared correction)
        "tensor": pairwise_similarity(aes, inner=gram),
        "hung": _hungarian_matrix(aes),
    }


def _heat(z, labels, *, fmt):
    fig = px.imshow(z, x=labels, y=labels, color_continuous_scale=SEQUENTIAL,
                    text_auto=fmt, zmin=z.min(), zmax=1.0)
    fig.update_layout(coloraxis_showscale=False)
    return fig.data[0]


def render(data: dict):
    labels = data["labels"]
    tensor = data["tensor"].cpu().numpy()
    hung = data["hung"].cpu().numpy()

    fig = make_subplots(
        rows=1, cols=2, horizontal_spacing=0.10,
        subplot_titles=("<b>Tensor (Wick-corrected)</b>", "<b>Hungarian (top-1024)</b>"),
    )
    fig.add_trace(_heat(tensor, labels, fmt=".2f"), row=1, col=1)
    fig.add_trace(_heat(hung, labels, fmt=".2f"), row=1, col=2)

    for c in (1, 2):
        fig.update_xaxes(side="bottom", row=1, col=c)
        fig.update_yaxes(autorange="reversed", row=1, col=c)
    fig.update_layout(coloraxis_showscale=False, font=FONT)
    fig.update_annotations(font_size=12)
    return style(fig, width=900, height=420)
