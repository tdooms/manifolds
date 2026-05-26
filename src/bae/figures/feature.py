"""Appendix figure — single-latent zoom-in for the active AE.

Reads the **active atlas** (per ``frontend/src/lib/manifest.json`` — the single
source of truth for "which AE is on stage"), picks ``LATENT_ID``, plots its activation
histogram, and writes a stats CSV with the per-latent metrics shown in the InfoBar.
"""
import json
import pathlib

import plotly.graph_objects as go
import polars as pl
import torch

from bae.analysis import atlas
from bae.analysis.spectrum import trace_norm_share
from bae.figures.theme import COLORS

LATENT_ID = 6885


def prepare(cache_dir: pathlib.Path) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    root = atlas.active()
    meta = json.loads((root / f"latent_{LATENT_ID:05d}.json").read_text())
    idx = pl.read_ipc(root / "index.feather")
    row = idx.filter(pl.col("latent_id") == LATENT_ID).to_dicts()[0]

    eig = torch.tensor(meta["eigvals"], dtype=torch.float64)
    top3_share = float(trace_norm_share(eig.unsqueeze(0))[0, 2])
    importance_x = row["importance"] * idx.height                           # ×-relative to typical latent

    (cache_dir / "stats.json").write_text(json.dumps({
        "density":    row["density"],
        "eff_rank":   row["eff_rank"],
        "support":    float(row["support"]),
        "importance": importance_x,
        "top3_share": top3_share,
        "h_scale":    meta["h_scale"],
        "eig_min":    float(eig.min()),
        "eig_max":    float(eig.max()),
    }, indent=2))
    pl.DataFrame({"counts": meta["histogram"]["counts"]}).write_ipc(cache_dir / "histogram.feather")
    (cache_dir / "edges.json").write_text(json.dumps(meta["histogram"]["edges"]))


def plot(cache_dir: pathlib.Path) -> go.Figure:
    counts = pl.read_ipc(cache_dir / "histogram.feather")["counts"]
    edges = pl.Series(values=json.loads((cache_dir / "edges.json").read_text()), dtype=pl.Float64)
    centers = edges.rolling_mean(2).slice(1)                                # (e_i + e_{i+1}) / 2
    width = (edges[1] - edges[0]) * 0.95
    fig = go.Figure(go.Bar(x=centers, y=counts, width=[width] * len(counts),
                           marker={"color": COLORS["composite"], "line": {"width": 0}}))
    fig.update_xaxes(title="<b>activation</b>", zeroline=True)
    fig.update_yaxes(title="<b>tokens</b>", type="log")
    return fig.update_layout(width=720, height=320)
