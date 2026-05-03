"""Cross-α similarity heatmaps. Both metrics use the per-composite cross-Gram
``F[k,k'] = ⟨B_k_a, B_k'_b⟩_F`` (one quimb contraction; see analysis.similarity.cross).

* **Frobenius**: ``2·‖F_ab‖_F / (‖F_aa‖_F + ‖F_bb‖_F)`` — Hilbert-Schmidt cosine.
  Permutation-invariant; avoids the linear cancellation that kills the summed-operator
  variant when composites are signed.
* **Hungarian**: composites pre-aligned via one-to-one bipartite matching on the
  cross-Gram, restricted to the top-K composites by norm.

Layout: 4 columns × 2 rows. Columns 1-3 are per-kind α-sweeps (12×12, init + 11 α);
column 4 compares the three kinds head-to-head at α=0.3 (3×3, in-cell values).
Each kind has its own white→colour gradient — dense red, sparse purple, identity
blue, cross gray.
"""
import pathlib
from itertools import product

import plotly.graph_objects as go
from plotly.subplots import make_subplots
from safetensors.torch import load_file, save_file

from analysis.similarity import pairwise
from autoencoders import Autoencoder
from figures import D_MODEL, MODEL_NAME
from figures.theme import COLORS, DISPLAY_NAMES, HOYERS

# (kind, tag, load-dims). d_hidden absent for non-Composite kinds.
SWEEPS = (
    ("dense",   "hsweep",   dict(d_hidden=D_MODEL * 16, d_latent=D_MODEL * 8)),
    ("mixed",   "hsweep2x", dict(d_hidden=D_MODEL * 16, d_latent=D_MODEL * 8)),
    ("vanilla", "hsweep",   dict(d_latent=D_MODEL * 16)),
)
CROSS_LABELS = ("dense", "sparse", "identity")
CROSS_ALPHA = 0.3
PALETTES = {kind: [(0.0, "#F5F7FA"), (1.0, COLORS[kind])] for kind in ("dense", "mixed", "vanilla")}
PALETTES["cross"] = [(0.0, "#F5F7FA"), (1.0, "#7A7A7A")]


def prepare(cache_dir: pathlib.Path) -> None:
    """Per-kind safetensors files keep partial re-runs cheap. Crashes loudly if any α
    checkpoint is missing — the figure depends on the full sweep."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    for kind, tag, dims in SWEEPS:
        aes = [Autoencoder.load(MODEL_NAME, kind, layer=18, d_model=D_MODEL,
                                hoyer=h, tags=(tag,), **dims).cuda().bfloat16() for h in HOYERS]
        for ae in aes:
            ae.canonicalize()
        proto = aes[0]
        uninit = type(proto)(proto.config).to(**proto._like())
        uninit.canonicalize()                                               # gauge-match the trained AEs
        frob, hung = pairwise([uninit, *aes])
        save_file({"frobenius": frob, "hungarian": hung}, cache_dir / f"{kind}.safetensors")
    cross_aes = [Autoencoder.load(MODEL_NAME, kind, layer=18, d_model=D_MODEL,
                                  hoyer=CROSS_ALPHA, tags=(tag,), **dims).cuda().bfloat16()
                 for kind, tag, dims in SWEEPS]
    for ae in cross_aes:
        ae.canonicalize()
    frob, hung = pairwise(cross_aes)
    save_file({"frobenius": frob, "hungarian": hung}, cache_dir / "cross.safetensors")


def plot(cache_dir: pathlib.Path) -> go.Figure:
    metrics = ("frobenius", "hungarian")
    sweep = {k: load_file(cache_dir / f"{k}.safetensors") for k, *_ in SWEEPS}
    cross_z = load_file(cache_dir / "cross.safetensors")

    titles = []
    for metric in metrics:
        for kind in (*[s[0] for s in SWEEPS], "cross"):
            z = cross_z[metric] if kind == "cross" else sweep[kind][metric]
            block = z if kind == "cross" else z[1:, 1:]                     # α-sweep: skip uninit row/col
            n = block.shape[0]
            pct = 100 * float(block.sum() - block.trace()) / (n * n - n)
            name = "Cross" if kind == "cross" else DISPLAY_NAMES[kind].capitalize()
            label = "Frobenius" if metric == "frobenius" else "Hungarian"
            titles.append(f"<b>{name} · {label}</b>"
                          f"<br><span style='font-size:11px;color:#666'>⟨off-diag⟩ = {pct:.0f}%</span>")

    fig = make_subplots(rows=2, cols=4, subplot_titles=titles,
                        horizontal_spacing=0.04, vertical_spacing=0.10)

    # α-sweep heatmaps (cols 1-3) and cross-kind heatmaps (col 4, in-cell values).
    for (c, (kind, *_)), (r, metric) in product(enumerate(SWEEPS, 1), enumerate(metrics, 1)):
        fig.add_heatmap(z=sweep[kind][metric].numpy(), colorscale=PALETTES[kind],
                        zmin=0, zmax=1, showscale=False, row=r, col=c)
    for r, metric in enumerate(metrics, 1):
        fig.add_heatmap(z=cross_z[metric].numpy(), x=CROSS_LABELS, y=CROSS_LABELS,
                        colorscale=PALETTES["cross"], zmin=0, zmax=1, showscale=False,
                        texttemplate="%{z:.2f}", textfont=dict(size=11, color="#282828"),
                        row=r, col=4)

    # Square cells; ticks hidden by default.
    fig.update_xaxes(showticklabels=False, ticks="", constrain="domain")
    for r, c in product((1, 2), range(1, 5)):
        fig.update_yaxes(scaleanchor=f"x{(r - 1) * 4 + c}", scaleratio=1, constrain="domain",
                         autorange="reversed", showticklabels=False, ticks="", row=r, col=c)

    # Bottom-row labels.
    # Cross col: kind names (dense / sparse / identity), no tick marks.
    fig.update_xaxes(showticklabels=True, ticks="",
                     tickfont=dict(size=10, color="#444"), row=2, col=4)
    # α-sweep cols: two labels on the same axis (guaranteed same baseline) — "random" at
    # cell 0, "←  dense   sparse  →" centered at cell 6. No tick marks.
    for c in range(1, 4):
        fig.update_xaxes(showticklabels=True, ticks="", tickmode="array",
                         tickvals=[0, 6], ticktext=["random", "←  dense   sparse  →"],
                         tickfont=dict(size=10, color="#444"), row=2, col=c)

    for ann in fig.layout.annotations:
        ann.font = dict(size=13, color="#282828", weight=500)

    return fig.update_layout(width=240 * 4, height=560, margin=dict(t=46, b=10, l=22, r=10))
