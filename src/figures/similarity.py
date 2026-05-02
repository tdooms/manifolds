"""Cross-α similarity heatmaps. Both metrics use the per-composite cross-Gram
``F[k,k'] = ⟨B_k_a, B_k'_b⟩_F`` (one quimb contraction; see analysis.similarity.cross).

* **Frobenius**: ``2·‖F_ab‖_F / (‖F_aa‖_F + ‖F_bb‖_F)`` — Hilbert-Schmidt cosine.
  Permutation-invariant; avoids the linear cancellation that kills the summed-operator
  variant when composites are signed.
* **Hungarian**: composites pre-aligned via one-to-one bipartite matching on the
  cross-Gram, restricted to the top-K composites by norm.

Layout: 4 columns × 2 rows. The first three columns are per-kind α-sweeps (12×12,
init + 11 α). The fourth column compares the three kinds head-to-head at α=0.3
(3×3, in-cell values, x-tick kind labels). Each column has its own white→colour
gradient — dense red, sparse purple, identity blue, cross-kind teal.
"""
import pathlib
from itertools import product

import plotly.graph_objects as go
from plotly.subplots import make_subplots
from safetensors.torch import load_file, save_file

from analysis.similarity import pairwise
from autoencoders import Autoencoder
from figures import MODEL_NAME
from figures.theme import COLORS, DISPLAY_NAMES, HOYERS

SWEEPS = (("dense", 8, "hsweep"), ("mixed", 8, "hsweep2x"), ("vanilla", 2, "hsweep"))
CROSS_LABELS = ("dense", "sparse", "identity")                              # column-4 ordering matches SWEEPS
CROSS_ALPHA = 0.3
PALETTES = {kind: [(0.0, "#F5F7FA"), (1.0, COLORS[kind])]                   # white → kind colour per column
            for kind in ("dense", "mixed", "vanilla")}
PALETTES["cross"] = [(0.0, "#F5F7FA"), (1.0, "#7A7A7A")]                    # cross: dark gray (matches topk)


def prepare(cache_dir: pathlib.Path) -> None:
    """Per-kind safetensors files keep partial re-runs cheap — a bug in one kind's
    matrices doesn't force re-computing the others. Crashes if any α checkpoint is
    missing; the figure depends on the full sweep."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    for kind, bottleneck, tag in SWEEPS:
        aes = [Autoencoder.load(MODEL_NAME, kind, layer=18, expansion=16, bottleneck=bottleneck,
                                hoyer=h, tags=(tag,)).cuda().bfloat16() for h in HOYERS]
        for ae in aes:
            ae.canonicalize()
        proto = aes[0]
        uninit = type(proto)(proto.config).to(**proto._like())
        uninit.canonicalize()                                               # gauge-match the trained AEs
        frob, hung = pairwise([uninit, *aes])
        save_file({"frobenius": frob, "hungarian": hung}, cache_dir / f"{kind}.safetensors")
    cross_aes = [Autoencoder.load(MODEL_NAME, k, layer=18, expansion=16, bottleneck=b,
                                  hoyer=CROSS_ALPHA, tags=(t,)).cuda().bfloat16() for k, b, t in SWEEPS]
    for ae in cross_aes:
        ae.canonicalize()
    frob, hung = pairwise(cross_aes)
    save_file({"frobenius": frob, "hungarian": hung}, cache_dir / "cross.safetensors")


def plot(cache_dir: pathlib.Path) -> go.Figure:
    metrics = ("frobenius", "hungarian")
    sweep = {k: load_file(cache_dir / f"{k}.safetensors") for k, *_ in SWEEPS}
    cross_z = load_file(cache_dir / "cross.safetensors")

    titles = []                                                             # row-major: r1c1..r1c4, r2c1..r2c4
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

    for (c, (kind, *_)), (r, metric) in product(enumerate(SWEEPS, 1), enumerate(metrics, 1)):
        # No categorical x/y labels — that would force a category axis and override the
        # ``tickvals=[0,1,11]`` random/dense/sparse anchors below.
        fig.add_heatmap(z=sweep[kind][metric].numpy(), colorscale=PALETTES[kind],
                        zmin=0, zmax=1, showscale=False, row=r, col=c)
    for r, metric in enumerate(metrics, 1):                                 # cross-kind, column 4: in-cell values
        fig.add_heatmap(z=cross_z[metric].numpy(), x=CROSS_LABELS, y=CROSS_LABELS,
                        colorscale=PALETTES["cross"], zmin=0, zmax=1, showscale=False,
                        texttemplate="%{z:.2f}", textfont=dict(size=11, color="#282828"),
                        row=r, col=4)

    fig.update_xaxes(showticklabels=False, ticks="", constrain="domain")
    for r, c in product((1, 2), range(1, 5)):
        fig.update_yaxes(scaleanchor=f"x{(r - 1) * 4 + c}", scaleratio=1, constrain="domain",
                         autorange="reversed", showticklabels=False, ticks="", row=r, col=c)
    # Bottom-row x-tick labels: cross shows kind names; α-sweep cols anchor the α-range
    # with three semantic labels (random init, dense at α=0, sparse at α=1).
    fig.update_xaxes(showticklabels=True, ticks="outside",
                     tickfont=dict(size=10, color="#444"), row=2, col=4)
    # Bottom-row α-sweep cols: a "random" tick at cell 0 plus an x-axis title that
    # plotly auto-positions below the tick labels. Both auto-fit in the bottom margin.
    for c in range(1, 4):
        fig.update_xaxes(showticklabels=True, ticks="outside", tickmode="array",
                         tickvals=[0], ticktext=["random"],
                         tickfont=dict(size=10, color="#444"),
                         title=dict(text="←  dense   sparse  →",
                                    font=dict(size=10, color="#666"), standoff=12),
                         row=2, col=c)
    # Subplot titles: 13pt at plotly default position.
    for ann in fig.layout.annotations:
        ann.font = dict(size=13, color="#282828", weight=500)

    return fig.update_layout(width=240 * 4, height=560, margin=dict(t=46, b=10, l=22, r=10))
