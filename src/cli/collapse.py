"""Diagnose neuron collapse on a trained autoencoder via Aurora-style leverage scores.

    uv run collapse _weights/qwen3.5-0.8b/production/composite-l18-x16-b8-h3e-1

Reads the AE checkpoint and the existing dashboard ``index.feather`` (per-latent
``density``, ``importance``, ``support``); computes Aurora row leverage
``ℓᵢ = ‖Uᵢ‖²`` for every 2-D weight; writes a single self-contained Plotly HTML
report.

Tilde's `Aurora <https://blog.tilderesearch.com/blog/aurora>`_ attributes bimodal
per-latent importance to anisotropic row-norm distribution in Muon's polar-factor
update on tall matrices. ``Composite``'s L, R are 16:1 tall — the regime Aurora
targets.
"""
import argparse
import pathlib

import polars as pl
import torch
from loguru import logger
from plotly import graph_objects as go
from plotly.subplots import make_subplots
from torch import Tensor

import figures.theme  # noqa: F401  — registers the paper template
from autoencoders import MANIFOLDS, WEIGHTS, Autoencoder
from figures.theme import COLORS, INK


def leverage(w: Tensor) -> Tensor:
    """Per-row Aurora leverage ``ℓᵢ = ‖Uᵢ‖²`` where ``U`` is the left singular vectors.
    Sum invariant: ``Σ ℓᵢ = min(m, n)``; population mean ``min(m, n) / m``."""
    U, _, _ = torch.linalg.svd(w, full_matrices=False)
    return U.square().sum(-1)


def inherited(D: Tensor, lev_L: Tensor, lev_R: Tensor) -> Tensor:
    """Per-latent leverage inherited via D from the bilinear hidden product ``Lx ⊙ Rx``.
    Hidden feature j is alive iff *both* row L_j and row R_j carry update mass — so
    use the product of leverages, weighted by ``D[k,j]²`` for latent k."""
    w = D.square()
    return (w * (lev_L * lev_R)).sum(-1) / w.sum(-1).clamp_min(1e-30)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("weights", type=pathlib.Path, help="path to the AE weights folder")
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("artifacts/paper/figures"),
                    help="output directory for the HTML report")
    args = ap.parse_args()

    weights = args.weights.resolve()
    base, *rest = weights.relative_to(WEIGHTS.resolve()).parts
    name = "/".join(rest)

    ae = Autoencoder.from_path(weights).float()
    ae.canonicalize()
    L = ae.left.weight.detach()
    R = ae.right.weight.detach()
    D = ae.down.weight.detach()
    color = COLORS.get(ae.config.kind, "#7B5C8E")

    lev_L = leverage(L)
    lev_R = leverage(R)
    lev_D = leverage(D)
    # SVD invariant: U has min(m,n) orthonormal columns, so Σᵢ ‖Uᵢ‖² = min(m,n) by construction.
    # Loose tolerance: weights are stored bf16, SVD computed fp32.
    assert torch.allclose(lev_L.sum(), torch.tensor(float(min(L.shape))), rtol=1e-2)
    assert torch.allclose(lev_R.sum(), torch.tensor(float(min(R.shape))), rtol=1e-2)
    assert torch.allclose(lev_D.sum(), torch.tensor(float(min(D.shape))), rtol=1e-2)

    inh = inherited(D, lev_L, lev_R)

    feather = MANIFOLDS / base / name / "index.feather"
    latents = pl.read_ipc(feather).with_columns(
        pl.Series("inherited", inh.cpu()),
        pl.col("importance").log10().alias("log_importance"),
    )

    # Population means + tail counts (the headline numbers).
    target_LR = min(L.shape) / L.shape[0]                                             # n / m for L, R
    target_D  = min(D.shape) / D.shape[0]
    dead_L = (lev_L < 0.5 * target_LR).sum().item()
    dead_R = (lev_R < 0.5 * target_LR).sum().item()
    dead_latent = (latents["importance"] < 0.5 * latents["importance"].mean()).sum()
    rho = latents.select(pl.corr("log_importance", "inherited")).item()
    n_lat = latents.height
    logger.info(f"L  rows below 0.5·n/m  ({target_LR:.4f}): {dead_L:>5}/{L.shape[0]} ({100*dead_L/L.shape[0]:.1f}%)")
    logger.info(f"R  rows below 0.5·n/m  ({target_LR:.4f}): {dead_R:>5}/{R.shape[0]} ({100*dead_R/R.shape[0]:.1f}%)")
    logger.info(f"latents below 0.5·mean importance: {dead_latent:>5}/{n_lat} ({100*dead_latent/n_lat:.1f}%)")
    logger.info(f"corr(log_importance, inherited_leverage) = {rho:.3f}  (Aurora predicts positive)")

    fig = make_subplots(
        rows=3, cols=3,
        subplot_titles=(
            f"importance (log) — {dead_latent}/{latents.height} below ½ mean",
            "density",
            "support (encoder nonzeros per latent)",
            f"leverage L — {L.shape[0]}×{L.shape[1]}, target={target_LR:.4f}",
            f"leverage R — {R.shape[0]}×{R.shape[1]}, target={target_LR:.4f}",
            f"leverage D — {D.shape[0]}×{D.shape[1]}, target={target_D:.4f}",
            "density vs log importance",
            f"inherited leverage vs log importance — ρ = {rho:.2f}",
            "support vs log importance",
        ),
        horizontal_spacing=0.07, vertical_spacing=0.10,
    )

    bar = dict(marker_color=color, opacity=0.85)
    fig.add_trace(go.Histogram(x=latents["log_importance"], nbinsx=80, **bar), row=1, col=1)
    fig.add_trace(go.Histogram(x=latents["density"],         nbinsx=80, **bar), row=1, col=2)
    fig.add_trace(go.Histogram(x=latents["support"],         nbinsx=80, **bar), row=1, col=3)

    fig.add_trace(go.Histogram(x=lev_L.cpu(), nbinsx=80, **bar), row=2, col=1)
    fig.add_trace(go.Histogram(x=lev_R.cpu(), nbinsx=80, **bar), row=2, col=2)
    fig.add_trace(go.Histogram(x=lev_D.cpu(), nbinsx=80, **bar), row=2, col=3)
    fig.add_vline(x=target_LR, line_dash="dot", line_color=INK, opacity=0.6, row=2, col=1)
    fig.add_vline(x=target_LR, line_dash="dot", line_color=INK, opacity=0.6, row=2, col=2)
    fig.add_vline(x=target_D,  line_dash="dot", line_color=INK, opacity=0.6, row=2, col=3)

    pt = dict(mode="markers", marker=dict(size=2.4, opacity=0.35, color=color))
    fig.add_trace(go.Scatter(x=latents["log_importance"], y=latents["density"],   **pt), row=3, col=1)
    fig.add_trace(go.Scatter(x=latents["log_importance"], y=latents["inherited"], **pt), row=3, col=2)
    fig.add_trace(go.Scatter(x=latents["log_importance"], y=latents["support"],   **pt), row=3, col=3)

    fig.update_layout(title=f"collapse audit — {base}/{name}", showlegend=False,
                      height=1000, width=1500)

    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.out / f"collapse-{name.replace('/', '-')}"
    fig.write_html(stem.with_suffix(".html"))
    fig.write_image(stem.with_suffix(".png"), width=1500, height=1000, scale=2)
    logger.info(f"wrote {stem}.{{html,png}}")


if __name__ == "__main__":
    main()
