"""Per-composite spectral geometry — how "manifold-y" are the latents?

For each composite k in two production-grade AEs (composite + quadratic, layer 18, α=0.3),
eigh the symmetric bilinear form B_k. The cache stores the raw inputs we need:

* ``eigvals[k]`` — full spectrum of B_k, shape ``(d_model,)``.
* ``support[k]`` — ``‖down[k]‖₀``, encoder feature support of B_k.

Derived metrics are computed at plot time. The headline quantity is

    E_r(k) := Σ_{i ≤ r} |λ_i| / Σ_i |λ_i|

— top-r share of B_k's *trace norm* (linear in λ, matching how an eigvector
contributes to ``B``). Low E_1 + high E_3 ⇒ "low-D manifold, not 1D".

Three panels (composite vs quadratic overlaid):

  1. Median E_r vs r with 25-75 IQR band (r ∈ {1, .., 10}).
  2. Histogram of E_1 — top-1 share per composite.
  3. Histogram of E_3 — top-3 share per composite.
"""
import pathlib

import plotly.graph_objects as go
import torch
from plotly.subplots import make_subplots
from safetensors.torch import load_file, save_file

from analysis.spectrum import eigvalsh_per_latent, encoder_support, trace_norm_share
from autoencoders import WEIGHTS, Autoencoder, Config
from figures.theme import COLORS, INK

MODEL_NAME = "Qwen/Qwen3.5-0.8B"
D_MODEL = 1024
LAYER = 18
HOOK = "mlp"
BASE = f"{MODEL_NAME.lower().split('/')[-1]}-l{LAYER:02d}-{HOOK}"

# (kind, tags, load-dims). Production composite is the un-tagged save; quadratic at α=0.3
# is under the hsweep tag (no separate "production" save was kept).
AES = (
    ("composite", (),         dict(d_hidden=D_MODEL * 16, d_latent=D_MODEL * 8)),
    ("quadratic", ("hsweep",), dict(d_hidden=D_MODEL * 16, d_latent=D_MODEL * 8)),
)
ALPHA = 0.3


def prepare(cache_dir: pathlib.Path) -> None:
    """One safetensors per kind: full eigvals (m, d_model) + support."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    for kind, tags, dims in AES:
        name = Config(kind=kind, d_model=D_MODEL, hoyer=ALPHA, tags=tags, **dims).name
        ae = Autoencoder.from_path(WEIGHTS / BASE / name).cuda().bfloat16()
        ae.canonicalize()
        ids = torch.arange(ae.down.weight.shape[0], device=ae.down.weight.device)
        save_file({"eigvals": eigvalsh_per_latent(ae, ids).float().cpu(),
                   "support": encoder_support(ae, ids).cpu().to(torch.int32)},
                  cache_dir / f"{kind}.safetensors")


# Three in-theme shades per kind for E_1 / E_3 / E_5 — dark → base → light, ~30% lightness
# steps each so adjacent histograms are clearly distinguishable.
SHADES = {
    "composite": ("#3F2A52", "#7B5C8E", "#CDB8DD"),
    "quadratic": ("#7A2624", "#C2514E", "#EBB8B5"),
}


def plot(cache_dir: pathlib.Path) -> go.Figure:
    metrics = {}
    for kind, *_ in AES:
        blob = load_file(cache_dir / f"{kind}.safetensors")
        metrics[kind] = {"er": trace_norm_share(blob["eigvals"]),
                         "support": blob["support"]}
    alive = {kind: m["support"] >= 3 for kind, m in metrics.items()}

    r_max = 10
    rs_show = (1, 3, 5)
    titles = ("<b>Composite · fraction captured by top-r</b>",
              "<b>Quadratic · fraction captured by top-r</b>",
              "<b>Median · fraction captured by top-r</b>")
    fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.06,
                        subplot_titles=titles)

    # Per-panel legend so each legend sits centred under its own subplot title; a single
    # combined legend would have to pick one anchor for all three.
    for col, (kind, *_) in enumerate(AES, 1):
        er = metrics[kind]["er"][alive[kind]]
        for r, color in zip(rs_show, SHADES[kind]):
            fig.add_histogram(x=er[:, r - 1], name=f"r={r}",
                              legend=f"legend{col}",
                              opacity=0.75, marker=dict(color=color),
                              xbins=dict(start=0, end=1.01, size=0.025),
                              row=1, col=col)
        fig.update_xaxes(range=[0, 1], row=1, col=col)

    rs = torch.arange(1, r_max + 1)
    qs = torch.tensor([0.25, 0.5, 0.75])
    for kind, *_ in AES:
        er = metrics[kind]["er"][alive[kind], :r_max]
        p25, p50, p75 = er.quantile(qs, dim=0)
        r, g, b = (int(COLORS[kind].lstrip("#")[i:i + 2], 16) for i in (0, 2, 4))
        fillcolor = f"rgba({r},{g},{b},0.18)"
        fig.add_scatter(x=rs, y=p75, mode="lines", line=dict(width=0),
                        showlegend=False, row=1, col=3)
        fig.add_scatter(x=rs, y=p25, mode="lines", line=dict(width=0),
                        fill="tonexty", fillcolor=fillcolor,
                        showlegend=False, row=1, col=3)
        fig.add_scatter(x=rs, y=p50, mode="lines+markers", legend="legend3",
                        line=dict(color=COLORS[kind], width=3),
                        marker=dict(size=7), name=kind, row=1, col=3)

    # Subplot title above (y=1.10), per-panel legend below it (y=1.01). Both
    # centered on each panel column — legends use xanchor="center" + the column's x.
    for ann in fig.layout.annotations:
        ann.font = dict(size=13, color=INK)
        ann.y = 1.10
    pos = lambda x: dict(orientation="h", x=x, y=1.01, xanchor="center",
                          yanchor="bottom", traceorder="normal",
                          bgcolor="rgba(255,255,255,0)")
    return fig.update_layout(
        width=1200, height=400, barmode="overlay", showlegend=True,
        margin=dict(t=60, b=20, l=50, r=10),
        legend=pos(0.147), legend2=pos(0.5), legend3=pos(0.853),
    )
