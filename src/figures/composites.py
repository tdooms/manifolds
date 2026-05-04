"""Per-composite spectral geometry — how "manifold-y" are the latents?

For each composite k in two production-grade AEs (sparse + dense, layer 18, α=0.3),
eigh the symmetric bilinear form B_k. The cache stores the raw inputs we need:

* ``eigvals[k]`` — full spectrum of B_k, shape ``(d_model,)``.
* ``support[k]`` — ``‖down[k]‖₀``, encoder feature support of B_k.

Derived metrics are computed at plot time. The headline quantity is

    E_r(k) := Σ_{i ≤ r} |λ_i| / Σ_i |λ_i|

— top-r share of B_k's *trace norm* (linear in λ, matching how an eigvector
contributes to ``B``). Low E_1 + high E_3 ⇒ "low-D manifold, not 1D".

Three panels (sparse vs dense overlaid):

  1. Median E_r vs r with 25-75 IQR band (r ∈ {1, .., 10}).
  2. Histogram of E_1 — top-1 share per composite.
  3. Histogram of E_3 — top-3 share per composite.
"""
import pathlib

import numpy as np
import plotly.graph_objects as go
import torch
from einops import einsum
from plotly.subplots import make_subplots
from safetensors.torch import load_file, save_file

from analysis.manifold import topk_eigh_chunked
from autoencoders import Autoencoder
from figures import D_MODEL, MODEL_NAME
from figures.theme import COLORS, INK

# (kind, tags, load-dims). Production sparse is the un-tagged save; dense at α=0.3
# is under the hsweep tag (no separate "production" save was kept).
AES = (
    ("sparse", (),         dict(d_hidden=D_MODEL * 16, d_latent=D_MODEL * 8)),
    ("dense",  ("hsweep",), dict(d_hidden=D_MODEL * 16, d_latent=D_MODEL * 8)),
)
ALPHA = 0.3


def prepare(cache_dir: pathlib.Path) -> None:
    """One safetensors per kind: full eigvals (m, d_model) + support."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    for kind, tags, dims in AES:
        ae = Autoencoder.load(MODEL_NAME, kind, layer=18, d_model=D_MODEL,
                              hoyer=ALPHA, tags=tags, **dims).cuda().bfloat16()
        ae.canonicalize()
        down, left, right = ae.down.weight, ae.left.weight, ae.right.weight
        support = (down.abs() > 1e-10).sum(-1)
        m = down.shape[0]

        # Default args bind the loop's tensors into the closure (B023 otherwise).
        def chunked_forms(s, e, *, _down=down, _left=left, _right=right, _supp=support):
            forms = torch.empty(e - s, _left.shape[1], _left.shape[1], device=_down.device)
            for j, k in enumerate(range(s, e)):
                inds = _down[k].abs().argsort(descending=True)[:_supp[k].item()]
                sym = einsum(_down[k, inds], _left[inds], _right[inds], "n, n a, n b -> a b")
                forms[j] = 0.5 * (sym + sym.T)
            return forms

        # K=1 for u_top/l_top (we discard them); only the full ``eigvals`` matters.
        eigvals, _, _ = topk_eigh_chunked(chunked_forms, m, K=1, chunk=128, device=down.device)
        save_file({"eigvals": eigvals.float().cpu(),
                   "support": support.cpu().to(torch.int32)},
                  cache_dir / f"{kind}.safetensors")


def _band(hex_color: str, alpha: float) -> str:
    r, g, b = (int(hex_color.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


# Three in-theme shades per kind for E_1 / E_3 / E_5 — dark → base → light, ~30% lightness
# steps each so adjacent histograms are clearly distinguishable.
SHADES = {
    "sparse": ("#3F2A52", "#7B5C8E", "#B08FC8"),
    "dense":  ("#7A2624", "#C2514E", "#D88B88"),
}


def _metrics(eigvals: torch.Tensor, support: torch.Tensor) -> dict[str, np.ndarray]:
    """Per-composite quantities derived from the raw spectrum.

    ``e_r[k, r]`` = fraction of B_k's trace-norm (Σ|λ|) in its top-(r+1) eigenvectors.
    Trace-norm share, not Frobenius (λ²) — eigenvalues enter B linearly, so this is
    the more natural ‘fraction of the spectrum captured by top-r' quantity.
    """
    desc = eigvals.abs().sort(dim=-1, descending=True).values
    total = desc.sum(-1, keepdim=True).clamp_min(1e-12)
    er = (desc.cumsum(-1) / total).numpy()                                  # (m, d_model)
    return {"er": er, "support": support.numpy()}


def plot(cache_dir: pathlib.Path) -> go.Figure:
    metrics = {kind: _metrics(**load_file(cache_dir / f"{kind}.safetensors"))
               for kind, *_ in AES}
    alive = {kind: m["support"] >= 3 for kind, m in metrics.items()}

    r_max = 10
    rs_show = (1, 3, 5)
    fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.06)            # titles live in the legends

    # Panels 1-2: per-kind histograms; r ∈ {1, 3, 5} in three shades of the kind colour.
    for col, (kind, *_) in enumerate(AES, 1):
        er = metrics[kind]["er"][alive[kind]]
        for r, color in zip(rs_show, SHADES[kind]):
            fig.add_histogram(x=er[:, r - 1], name=f"r={r}",
                              legend=f"legend{col}",
                              opacity=0.75, marker=dict(color=color),
                              xbins=dict(start=0, end=1.01, size=0.025),
                              row=1, col=col)
        fig.update_xaxes(range=[0, 1], row=1, col=col)

    # Panel 3: median E_r with 25-75 IQR band, sparse vs dense.
    rs = np.arange(1, r_max + 1)
    for kind, *_ in AES:
        er = metrics[kind]["er"][alive[kind], :r_max]
        p25, p50, p75 = np.percentile(er, [25, 50, 75], axis=0)
        fig.add_scatter(x=rs, y=p75, mode="lines", line=dict(width=0),
                        showlegend=False, row=1, col=3)
        fig.add_scatter(x=rs, y=p25, mode="lines", line=dict(width=0),
                        fill="tonexty", fillcolor=_band(COLORS[kind], 0.18),
                        showlegend=False, row=1, col=3)
        fig.add_scatter(x=rs, y=p50, mode="lines+markers", legend="legend3",
                        line=dict(color=COLORS[kind], width=2.4),
                        marker=dict(size=6), name=kind, row=1, col=3)

    # Each panel's title lives inside its own legend (``title.side="top"``) so plotly
    # draws title + items as one block in the top margin — no chart overlap, no
    # second annotation to keep aligned.
    legends = (
        ("legend",  0.147, "Sparse · fraction captured by top-r"),
        ("legend2", 0.500, "Dense · fraction captured by top-r"),
        ("legend3", 0.853, "Median · fraction captured by top-r"),
    )
    return fig.update_layout(
        width=1200, height=380, barmode="overlay", showlegend=True,
        margin=dict(t=50, b=20, l=50, r=10),
        **{name: dict(orientation="h", x=x, y=1.18, xanchor="center", yanchor="top",
                       traceorder="normal", bgcolor="rgba(255,255,255,0)",
                       title=dict(text=f"<b>{title}</b>", side="top",
                                  font=dict(size=13, color=INK)))
           for name, x, title in legends},
    )
