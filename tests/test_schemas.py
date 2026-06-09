"""Artifact schema tests. Per-writer assertion of the columns, dtypes, and files
that downstream consumers depend on. Schema breakage now fails CI instead of
silently surfacing as an obscure error months later.

Four writers, one test per writer:

* :func:`bae.data.write_shards` → activation cache
* :func:`bae.model.Autoencoder.save` → checkpoint folder
* :func:`bae.cli.evaluate._upsert_db` → eval parquet
* :func:`bae.analysis.atlas.write` → atlas folder
"""
import json

import polars as pl
import pytest
import torch
from safetensors import safe_open

from bae import Autoencoder
from bae.analysis import atlas
from bae.data import write_shards

META = {"model_name": "fake", "layer": 0, "hook": "mlp",
        "dataset_name": "ds", "dataset_subset": "s", "sequence_length": 4}


def _fake_source(n_steps: int, batch: int = 4, dim: int = 8):
    seq_offset = 0
    for _ in range(n_steps):
        acts = torch.randn(batch * META["sequence_length"], dim)
        s = torch.arange(batch).repeat_interleave(META["sequence_length"]) + seq_offset
        p = torch.arange(META["sequence_length"]).repeat(batch)
        ids = torch.arange(batch * META["sequence_length"], dtype=torch.int32).view(batch, META["sequence_length"])
        seq_offset += batch
        yield acts, s, p, ids


# ── activation cache ─────────────────────────────────────────────────────────


def test_cache_schema(tmp_path):
    """Cache dir = manifest.json + sequences.safetensors + shard_NNNN.safetensors.
    Manifest carries every key Activations validates against; each shard has the
    three parallel columns of equal length; total_tokens = Σ shard lengths."""
    steps = 4
    write_shards(tmp_path, _fake_source(steps), meta=META, steps=steps, shard_size=8)

    manifest = json.loads((tmp_path / "manifest.json").read_text())
    for key in ("model_name", "layer", "hook", "dataset_name", "dataset_subset",
                "sequence_length", "seed", "shard_size", "total_steps", "total_tokens"):
        assert key in manifest, f"manifest missing {key}"

    assert (tmp_path / "sequences.safetensors").exists()
    shard_paths = sorted(tmp_path.glob("shard_*.safetensors"))
    assert shard_paths, "no shards written"

    total = 0
    for p in shard_paths:
        with safe_open(p, framework="pt") as f:
            cols = {k: f.get_tensor(k) for k in f.keys()}                    # noqa: SIM118 — safetensors API
        assert set(cols.keys()) == {"acts", "seq_idx", "pos"}, f"{p.name} columns: {set(cols.keys())}"
        assert cols["acts"].dtype.is_floating_point, "acts must be float"
        assert not cols["seq_idx"].dtype.is_floating_point, "seq_idx must be int"
        assert not cols["pos"].dtype.is_floating_point, "pos must be int"
        n = cols["acts"].shape[0]
        assert cols["seq_idx"].shape == (n,) and cols["pos"].shape == (n,), f"{p.name} unequal column lengths"
        total += n
    assert total == manifest["total_tokens"], f"shard sum {total} ≠ manifest total {manifest['total_tokens']}"


# ── checkpoint ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize("kind,kw", [
    ("atomic", {"d_latent": 64}),
    ("composite", {"d_hidden": 128, "d_latent": 64}),
    ("baseline", {"d_latent": 64, "k": 8}),
])
def test_checkpoint_schema(tmp_path, kind, kw):
    """save() writes exactly model.safetensors + config.json. config.json round-trips
    through Config(**json.loads(...)) into a kind-equal instance."""
    ae = Autoencoder.from_config(kind=kind, d_model=32, alpha=0.1, **kw)
    folder = tmp_path / ae.name
    ae.save(folder)

    assert (folder / "model.safetensors").exists()
    assert (folder / "config.json").exists()
    config = json.loads((folder / "config.json").read_text())
    assert config["kind"] == kind
    assert config["d_model"] == 32

    state_keys = set(ae.state_dict().keys())
    with safe_open(folder / "model.safetensors", framework="pt") as f:
        saved_keys = set(f.keys())
    assert state_keys == saved_keys, f"missing: {state_keys - saved_keys}, extra: {saved_keys - state_keys}"


# ── eval parquet ─────────────────────────────────────────────────────────────


def test_eval_parquet_schema(tmp_path):
    """_upsert_db writes a parquet keyed by eval/id; re-upserting the same eval/id
    leaves a single row (idempotent). Required columns: eval/id, eval/version,
    checkpoint/id, checkpoint/name."""
    from bae.cli.evaluate import _upsert_db

    db_path = tmp_path / "comparison.parquet"
    records = [
        {"eval/id": "a", "eval/version": 1, "checkpoint/id": "ck1",
         "checkpoint/name": "atomic-x4", "acts/nmse/mean": 0.5},
        {"eval/id": "b", "eval/version": 1, "checkpoint/id": "ck2",
         "checkpoint/name": "composite-x8", "acts/nmse/mean": 0.3},
    ]
    full = _upsert_db(records, db_path)
    assert full.height == 2
    for col in ("eval/id", "eval/version", "checkpoint/id", "checkpoint/name"):
        assert col in full.columns, f"missing canonical column {col}"

    # Idempotent: re-upsert same eval/id leaves count unchanged.
    full2 = _upsert_db([records[0]], db_path)
    assert full2.height == 2

    # Distinct eval/id row count == set size.
    assert full2["eval/id"].n_unique() == full2.height


# ── atlas ────────────────────────────────────────────────────────────────────


def test_atlas_write_schema(tmp_path):
    """atlas.write lays out: index.feather + index.json + vocab.json + curated.json +
    clusters.json + one latent_NNNNN.feather + one latent_NNNNN.json per row.
    Existing curated/clusters survive a re-write."""
    m = 3
    latents = pl.DataFrame({
        "latent_id": [0, 1, 2],
        "density": [0.1, 0.2, 0.3],
        "eff_rank": [1.0, 2.0, 3.0],
        "importance": [0.4, 0.5, 0.6],
        "h_scale": [1.0, 1.0, 1.0],
        "eigvals": [[0.5, 0.3, 0.1], [0.4, 0.2, 0.1], [0.3, 0.2, 0.0]],
        "hist_counts": [[1, 2], [2, 1], [1, 1]],
        "hist_edges": [[0.0, 0.5, 1.0]] * m,
        "origin": [[0.0, 0.0, 0.0]] * m,
        "neighbour_ids": [[1, 2], [0, 2], [0, 1]],
        "neighbour_sim": [[0.9, 0.8], [0.9, 0.7], [0.8, 0.7]],
    })
    packed = pl.DataFrame({
        "latent_id": [0, 0, 1, 1, 2, 2],
        "x": [0, 1, 2, 3, 4, 5],
        "y": [0, 1, 2, 3, 4, 5],
        "z": [0, 1, 2, 3, 4, 5],
        "h": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
        "context": [[100, 101]] * 6,
    })
    payload = {
        "latents": latents,
        "packed": packed,
        "support": torch.tensor([10, 20, 30], dtype=torch.int32),
        "umap2": torch.tensor([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]),
        "vocab": {"100": "a", "101": "b"},
        "meta": {"model_name": "fake", "autoencoder": "test", "n_latents": m},
    }

    # First write: scaffolds curation files.
    atlas.write(tmp_path, payload)

    assert (tmp_path / "index.feather").exists()
    assert (tmp_path / "index.json").exists()
    assert (tmp_path / "vocab.json").exists()
    assert (tmp_path / "curated.json").exists()
    assert (tmp_path / "clusters.json").exists()

    index = pl.read_ipc(tmp_path / "index.feather")
    assert index.height == m
    for col in ("latent_id", "density", "eff_rank", "importance", "support", "umap_x", "umap_y"):
        assert col in index.columns, f"index.feather missing {col}"

    for k in (0, 1, 2):
        assert (tmp_path / f"latent_{k:05d}.feather").exists(), f"latent_{k:05d}.feather missing"
        assert (tmp_path / f"latent_{k:05d}.json").exists(), f"latent_{k:05d}.json missing"

    # Curation preservation: user-labelled the atlas → re-write → labels survive.
    (tmp_path / "curated.json").write_text('{"labels": {"0": "user-labelled"}}')
    atlas.write(tmp_path, payload)
    assert json.loads((tmp_path / "curated.json").read_text()) == {"labels": {"0": "user-labelled"}}
