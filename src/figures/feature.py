"""Appendix figure — single-composite zoom-in for the production AE.

Reads the production dashboard dump at ``AE_ROOT``, picks the hardcoded
``COMPOSITE_ID``, plots its activation histogram, and writes a sidecar with the
per-composite metrics shown in the website InfoBar (hoyer, eff_rank, support,
importance, top-3 spectral share).

Paper appendix figure — composite ID and AE root are baked in.
"""
import json
import pathlib

import plotly.graph_objects as go
import polars as pl
import torch

from autoencoders.paths import composite_json
from figures.theme import COLORS

COMPOSITE_ID = 6885
AE_ROOT = pathlib.Path("artifacts/manifolds/qwen3.5-0.8b/production/mixed-v2-l18-x16-b8-h3e-1")


def prepare(cache_dir: pathlib.Path) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads(composite_json(AE_ROOT, COMPOSITE_ID).read_text())
    idx = pl.read_ipc(AE_ROOT / "index.feather")
    row = idx.filter(pl.col("id") == COMPOSITE_ID).to_dicts()[0]

    eig = torch.tensor(meta["eigvals"], dtype=torch.float64)
    sq = (eig * eig).sort(descending=True).values
    eff_rank_from_eig = float(eig.abs().sum().pow(2) / sq.sum())            # (Σ|λ|)² / Σλ² — sanity vs index
    top3_share = float((sq[0] + sq[1] + sq[2]) / sq.sum())
    importance_x = row["importance"] * idx.height                           # ×-relative to typical composite

    sidecar = (
        f"# composite {COMPOSITE_ID:05d} — production AE (mixed-v2-l18-x16-b8-h3e-1)\n"
        f"hoyer       = {row['hoyer']:.4f}    # (‖h‖₁/‖h‖₂ − 1) / (√n − 1) on per-token firing values\n"
        f"eff_rank    = {row['eff_rank']:.4f}  # (Σ|λ|)² / Σλ²  (from index.feather)\n"
        f"eff_rank    = {eff_rank_from_eig:.4f}  # recomputed from eigvals (sanity)\n"
        f"support_nnz = {row['nnz']}        # ‖down[k]‖₀ — non-zero encoder features feeding this composite\n"
        f"importance  = {importance_x:.3f}×    # tr(B)² + 2‖B‖²_F, normalised so the average composite reads 1×\n"
        f"top3_share  = {top3_share*100:.1f}%   # λ₁² + λ₂² + λ₃² over Σλ² — fidelity of the 3D scatter\n"
        f"h_scale     = {meta['h_scale']:.2f}  # max |firing value| over the cache (per-composite int8 dequant scale)\n"
        f"eig_min     = {float(eig.min()):.4f}\n"
        f"eig_max     = {float(eig.max()):.4f}\n"
        f"neighbours[:5] = {meta['neighbours'][:5]}\n"
    )
    pl.DataFrame({"counts": meta["histogram"]["counts"]}).write_ipc(cache_dir / "histogram.feather")
    (cache_dir / "edges.json").write_text(json.dumps(meta["histogram"]["edges"]))
    (cache_dir / "sidecar.txt").write_text(sidecar)


def plot(cache_dir: pathlib.Path) -> go.Figure:
    counts = pl.read_ipc(cache_dir / "histogram.feather")["counts"]
    edges = pl.Series(values=json.loads((cache_dir / "edges.json").read_text()), dtype=pl.Float64)
    centers = edges.rolling_mean(2).slice(1)                                # (e_i + e_{i+1}) / 2
    width = (edges[1] - edges[0]) * 0.95
    fig = go.Figure(go.Bar(x=centers, y=counts, width=[width] * len(counts),
                           marker=dict(color=COLORS["mixed"], line=dict(width=0))))
    fig.update_xaxes(title="<b>activation</b>", zeroline=True, zerolinecolor="#999")
    fig.update_yaxes(title="<b>tokens</b>", type="log")
    return fig.update_layout(width=720, height=320)
