"""Tests for the manifold sampling pipeline — Path 1 sampling on real AEs.

Covers: shapes; that each kept sample's ``h`` value matches ``ae.encode(x)[k]`` for the
token it provenance-resolves to; density bounds; neighbour-self exclusion.
"""
import torch

from analysis.manifold import sample
from analysis.similarity import neighbours, self_similarity
from autoencoders import Autoencoder
from autoencoders.utils import Activations, write_shards

META = {"model_name": "fake", "layer": 0, "hook": "mlp",
        "dataset_name": "ds", "dataset_subset": "s", "sequence_length": 1}


def _fake_source(n_steps: int, batch: int, dim: int, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    for i in range(n_steps):
        yield (torch.randn(batch, dim, generator=g),
               torch.full((batch,), i, dtype=torch.int64),
               torch.arange(batch, dtype=torch.int64))


def _setup(tmp_path, *, dim=8, d_hidden=16, d_latent=8, steps=4, batch=4):
    """Random cache + a Composite AE on the same device."""
    write_shards(tmp_path, _fake_source(steps, batch, dim), meta=META, steps=steps, shard_size=8)
    cache = Activations(path=tmp_path, batch_size=batch)
    ae = Autoencoder.from_config(kind="composite", d_model=dim, d_hidden=d_hidden,
                                 d_latent=d_latent, hoyer=0.0, layer=0, tiles=1).float()
    return ae, cache


def _by_provenance(cache: Activations) -> dict[tuple[int, int], torch.Tensor]:
    """``(seq_idx, pos) → x`` lookup so tests can verify sampled values against the source."""
    out = {}
    for acts, seq_idx, pos in cache:
        for i in range(acts.shape[0]):
            out[(seq_idx[i].item(), pos[i].item())] = acts[i]
    return out


def test_sample_shapes(tmp_path):
    ae, cache = _setup(tmp_path)
    ids = torch.arange(ae.down.weight.shape[0])
    samples, latents = sample(ae, cache, ids, steps=4, n_samples=8)
    m, d = ae.down.weight.shape[0], ae.config.d_model
    assert samples.height == 8 * m
    assert samples.columns == ["latent_id", "x", "y", "z", "h", "seq_idx", "pos"]
    assert latents.height == m
    assert latents["eigvals"].to_torch().shape == (m, d)


def test_h_matches_encode(tmp_path):
    """Each sampled ``h`` must equal ``ae.encode(x)[latent_id]`` for the token its
    ``(seq_idx, pos)`` resolves to. This is the load-bearing correctness invariant."""
    ae, cache = _setup(tmp_path)
    ids = torch.arange(ae.down.weight.shape[0])
    samples, _ = sample(ae, cache, ids, steps=4, n_samples=8)
    by = _by_provenance(cache)
    for row in samples.iter_rows(named=True):
        key = (row["seq_idx"], row["pos"])
        if key not in by:                                                # uninitialised slot
            continue
        x = by[key]
        expected = ae.encode(x.unsqueeze(0))[0, row["latent_id"]]
        assert torch.allclose(torch.tensor(row["h"]), expected, atol=1e-4)


def test_density_in_unit_interval(tmp_path):
    ae, cache = _setup(tmp_path)
    ids = torch.arange(ae.down.weight.shape[0])
    _, latents = sample(ae, cache, ids, steps=4, n_samples=8)
    density = latents["density"].to_torch()
    assert (density >= 0).all() and (density <= 1).all()


def test_neighbours_excludes_self(tmp_path):
    ae, _ = _setup(tmp_path, d_hidden=32, d_latent=16)
    nbr_idx, _ = neighbours(self_similarity(ae))
    for i in range(nbr_idx.shape[0]):
        assert i not in nbr_idx[i].tolist()
