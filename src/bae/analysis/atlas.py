"""Atlas — the dashboard's static dataset (one folder per AE under ``artifacts/manifolds/``).

The frontend owns the schemas (Zod under ``frontend/src/lib/schemas/atlas.ts``);
this module is a dumb producer. Two functions: :func:`active` looks up which
atlas the dashboard currently points at, :func:`write` lays out a fresh one."""
import json
import pathlib

import polars as pl

from bae import MANIFOLDS
from bae.analysis import manifold


def active() -> pathlib.Path:
    """Atlas the frontend currently points at, per ``frontend/src/lib/manifest.json``."""
    m = json.loads(pathlib.Path("frontend/src/lib/manifest.json").read_text())
    return MANIFOLDS / m["base"] / m["name"]


def write(out: pathlib.Path, payload: dict) -> None:
    """Single I/O boundary; lay out a fresh atlas at ``out``.

    ``payload`` keys: ``latents`` (pl.DataFrame), ``packed`` (pl.DataFrame),
    ``support`` (Tensor), ``umap2`` (Tensor), ``vocab`` (dict), ``meta`` (dict).
    Preserves ``curated.json`` and ``clusters.json`` across re-writes."""
    out.mkdir(parents=True, exist_ok=True)
    latents, packed = payload["latents"], payload["packed"]
    manifold.write_per_latent(out, latents, packed)

    latents.select("latent_id", "density", "eff_rank", "importance").with_columns(
        pl.Series("support", payload["support"], dtype=pl.UInt16),
        pl.Series("umap_x",  payload["umap2"][:, 0], dtype=pl.Float32),
        pl.Series("umap_y",  payload["umap2"][:, 1], dtype=pl.Float32),
    ).write_ipc(out / "index.feather", compat_level=pl.CompatLevel.oldest())
    (out / "index.json").write_text(json.dumps(payload["meta"], indent=2))
    (out / "vocab.json").write_text(json.dumps(payload["vocab"]))
    if not (out / "curated.json").exists():
        (out / "curated.json").write_text('{"labels": {}}')
    if not (out / "clusters.json").exists():
        (out / "clusters.json").write_text("[]")
