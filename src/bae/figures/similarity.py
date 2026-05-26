"""Cross-α similarity heatmaps. Both metrics use the per-composite cross-Gram
``F[k,k'] = ⟨B_k_a, B_k'_b⟩_F`` (one quimb contraction; see analysis.similarity).

* **Frobenius**: ``‖F_ab‖_F / √(‖F_aa‖_F · ‖F_bb‖_F)`` — √cosine of the product-
  space tensor ``T = Σ_k B_k ⊗ B_k``. Permutation-invariant.
* **Hungarian**: top-K composites pre-aligned via one-to-one bipartite matching
  on the cross-Gram.

Layout: 4 columns × 2 rows. Columns 1-3 are per-kind α-sweeps (12×12, init + 11 α);
column 4 compares the three kinds head-to-head at α=0.3 (3×3, in-cell values).
Each kind has its own white→colour gradient — quadratic red, composite purple,
atomic blue, cross gray.
"""
import pathlib
from itertools import combinations, product

import plotly.graph_objects as go
import torch
from plotly.subplots import make_subplots
from safetensors.torch import load_file, save_file
from tqdm import tqdm

from bae import Autoencoder
from bae.analysis.forms import canonicalize
from bae.analysis.similarity import cross_gram, frobenius, hungarian
from bae.figures import ALPHAS, D_MODEL, load_ae
from bae.figures.theme import BG, COLORS

# (kind, tag, load-dims). d_hidden absent for non-Composite kinds.
SWEEPS = (
    ("quadratic", "hsweep",   {"d_hidden": D_MODEL * 16, "d_latent": D_MODEL * 8}),
    ("composite", "hsweep2x", {"d_hidden": D_MODEL * 16, "d_latent": D_MODEL * 8}),
    ("atomic",    "hsweep",   {"d_latent": D_MODEL * 16}),
)
CROSS_LABELS = tuple(s[0] for s in SWEEPS)
CROSS_ALPHA = 0.3
PALETTES = {kind: [(0.0, BG), (1.0, COLORS[kind])] for kind in (*CROSS_LABELS, "baseline")}
PALETTES["cross"] = PALETTES["baseline"]                                        # neutral grey for cross-kind heatmap


def pairwise(aes: list[Autoencoder], name: str, cache_dir: pathlib.Path) -> None:
    """Pairwise (frobenius, hungarian) over an AE list → ``<name>.safetensors``.
    Self-Grams cached once per AE; each pair pays one cross-Gram plus two
    scalar reductions, no recomputation."""
    self_grams = [cross_gram(ae, ae) for ae in aes]
    self_norms = [g.norm() for g in self_grams]
    self_diags = [g.diag() for g in self_grams]
    n = len(aes)
    frob, hung = torch.eye(n), torch.eye(n)
    for i, j in tqdm(list(combinations(range(n), 2)), desc=f"{name} pairs"):
        F = cross_gram(aes[i], aes[j])
        frob[i, j] = frob[j, i] = frobenius(F, self_norms[i], self_norms[j])
        hung[i, j] = hung[j, i] = hungarian(F, self_diags[i], self_diags[j])
    save_file({"frobenius": frob, "hungarian": hung}, cache_dir / f"{name}.safetensors")


def prepare(cache_dir: pathlib.Path) -> None:
    """Per-kind safetensors files keep partial re-runs cheap. Crashes loudly if any α
    checkpoint is missing — the figure depends on the full sweep. Bundles are loaded
    JIT (one at a time) so peak resident weights = one bundle (~4 GB on production
    composite), not the full sweep (~10 GB)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    for kind, tag, dims in SWEEPS:
        aes = [load_ae(kind, h, tag, dims) for h in ALPHAS]
        proto = aes[0]
        uninit = type(proto)(proto.config).to(next(proto.parameters()))
        canonicalize(uninit)                                               # match the trained AEs' gauge
        pairwise([uninit, *aes], kind, cache_dir)
        del aes, uninit, proto                                              # release VRAM before next bundle
    pairwise([load_ae(k, CROSS_ALPHA, t, d) for k, t, d in SWEEPS], "cross", cache_dir)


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
            titles.append(f"<b>{kind.capitalize()} · {metric.capitalize()}</b>"
                          f"<br><span style='font-size:11px;opacity:0.6'>⟨off-diag⟩ = {pct:.0f}%</span>")

    fig = make_subplots(rows=2, cols=4, subplot_titles=titles,
                        horizontal_spacing=0.04, vertical_spacing=0.10)

    # α-sweep heatmaps (cols 1-3) and cross-kind heatmaps (col 4, in-cell values).
    for (c, (kind, *_)), (r, metric) in product(enumerate(SWEEPS, 1), enumerate(metrics, 1)):
        fig.add_heatmap(z=sweep[kind][metric], colorscale=PALETTES[kind],
                        zmin=0, zmax=1, showscale=False, row=r, col=c)
    for r, metric in enumerate(metrics, 1):
        fig.add_heatmap(z=cross_z[metric], x=CROSS_LABELS, y=CROSS_LABELS,
                        colorscale=PALETTES["cross"], zmin=0, zmax=1, showscale=False,
                        texttemplate="%{z:.2f}", textfont={"size": 11},
                        row=r, col=4)

    # Square cells; ticks hidden by default.
    fig.update_xaxes(showticklabels=False, ticks="", constrain="domain")
    for r, c in product((1, 2), range(1, 5)):
        fig.update_yaxes(scaleanchor=f"x{(r - 1) * 4 + c}", scaleratio=1, constrain="domain",
                         autorange="reversed", showticklabels=False, ticks="", row=r, col=c)

    # Bottom-row labels. Cross col: kind names. α-sweep cols: two labels on the same axis
    # (guaranteed same baseline) — "random" at cell 0, "←  dense   sparse  →" centered at 6.
    fig.update_xaxes(showticklabels=True, ticks="", tickfont={"size": 10}, row=2, col=4)
    for c in range(1, 4):
        fig.update_xaxes(showticklabels=True, ticks="", tickmode="array",
                         tickvals=[0, 6], ticktext=["random", "←  dense   sparse  →"],
                         tickfont={"size": 10}, row=2, col=c)

    for ann in fig.layout.annotations:
        ann.font = {"size": 13, "weight": 500}

    return fig.update_layout(width=240 * 4, height=560, margin={"t": 46, "b": 10, "l": 22, "r": 10})
