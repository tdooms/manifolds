"""Appendix figure — single-feature zoom-in for the production AE.

For one composite of `mixed-v2-l18-x16-b8-h3e-1` (production), reads the dashboard
artifacts to plot its activation distribution and writes a sidecar `.txt` file with
the same per-composite metrics shown in the website InfoBar (density, effective
rank, support, importance, captured-by-top-3).
"""
import json
from pathlib import Path

import plotly.graph_objects as go
import polars as pl
import torch

from figures._constants import COLORS, GRID, style

FEATURE_ID = 6885
AE_ROOT = Path("artifacts/manifolds/qwen3.5-0.8b/production/mixed-v2-l18-x16-b8-h3e-1")
TXT_PATH = Path("artifacts/figures/txt/feature.txt")


def compute() -> dict:
    """Read the per-composite JSON + the AE-level index, compute eigval-derived stats,
    and return both the histogram and the sidecar text. ``render()`` writes the txt."""
    meta = json.loads((AE_ROOT / f"composite_{FEATURE_ID:05d}.json").read_text())
    idx = pl.read_ipc(AE_ROOT / "index.feather")
    row = idx.filter(pl.col("id") == FEATURE_ID).to_dicts()[0]

    eig = torch.tensor(meta["eigvals"], dtype=torch.float64)
    sq = (eig * eig).sort(descending=True).values
    eff_rank_eig = float(eig.abs().sum().pow(2) / sq.sum())                 # (Σ|λ|)² / Σλ²  — matches the website
    captured = float((sq[0] + sq[1] + sq[2]) / sq.sum())
    importance_x = row["importance"] * idx.height                           # ×-relative to typical composite

    sidecar = (
        f"# feature {FEATURE_ID:05d} — production AE (mixed-v2-l18-x16-b8-h3e-1)\n"
        f"density        = {row['density']:.4f}    # Hoyer (‖h‖₁/‖h‖₂ − 1) / (√n − 1) on firing values\n"
        f"effective_rank = {row['eff_rank']:.4f}  # (Σ|λ|)² / Σλ²  (index)\n"
        f"effective_rank = {eff_rank_eig:.4f}  # recomputed from eigvals (sanity)\n"
        f"support_nnz    = {row['nnz']}        # ‖down[k]‖₀ — non-zero encoder features\n"
        f"importance     = {importance_x:.3f}×    # tr(B)² + 2‖B‖²_F, normalised so mean = 1×\n"
        f"captured_top3  = {captured*100:.1f}%   # λ₁² + λ₂² + λ₃² over Σλ²\n"
        f"h_scale        = {meta['h_scale']:.2f}  # max |activation| over the cache\n"
        f"eig_min        = {float(eig.min()):.4f}\n"
        f"eig_max        = {float(eig.max()):.4f}\n"
        f"top_neighbours = {meta['neighbours_top20'][:5]}\n"
    )
    return {
        "counts": pl.DataFrame({"counts": meta["histogram"]["counts"]}),
        "edges":  pl.DataFrame({"edges":  meta["histogram"]["edges"]}),
        "sidecar": sidecar,
    }


def render(data: dict):
    TXT_PATH.parent.mkdir(parents=True, exist_ok=True)
    TXT_PATH.write_text(data["sidecar"])

    counts = data["counts"]["counts"]
    edges = data["edges"]["edges"]
    centers = edges.rolling_mean(2).slice(1)                                # (e_i + e_{i+1}) / 2
    width = (edges[1] - edges[0]) * 0.95

    fig = go.Figure(go.Bar(x=centers, y=counts, width=[width] * len(counts),
                           marker=dict(color=COLORS["mixed"], line=dict(width=0))))
    fig.update_xaxes(title="<b>activation</b>", gridcolor=GRID, zeroline=True, zerolinecolor="#999")
    fig.update_yaxes(title="<b>tokens</b>", type="log", gridcolor=GRID)
    return style(fig, width=720, height=320)
