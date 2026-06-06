"""Atlas — static dataset per AE under ``artifacts/manifolds/``. One function:
:func:`write` lays out a fresh atlas at the given path. The rendering frontend
lives in a separate repo and consumes this output."""
import json
import pathlib

import polars as pl

from bae.analysis import manifold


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
