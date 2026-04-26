"""CachedSampler build/read roundtrip + the load-bearing hook-target guard."""
import json

import pytest
import torch

from autoencoders.utils.cache import CachedSampler


class FakeBase:
    """Yields deterministic (acts, {'input_ids','attention_mask'}) per step."""
    def __init__(self, n_steps: int, batch: int = 2, seq: int = 4, dim: int = 8):
        self.n_steps, self.batch, self.seq, self.dim = n_steps, batch, seq, dim

    def __iter__(self):
        for i in range(self.n_steps):
            yield (
                torch.full((self.batch, self.seq, self.dim), float(i)),
                {"input_ids": torch.full((self.batch, self.seq), 1000 + i, dtype=torch.int64),
                 "attention_mask": torch.full((self.batch, self.seq), i % 2, dtype=torch.int64)},
            )


class Exploding:
    def __iter__(self):
        raise AssertionError("base must not be iterated")


META = {"model_name": "fake", "hook_layer": 0, "hook_target": "mlp"}


def _sampler(path, base, steps, shard_size=4):
    return CachedSampler(base=base, path=path, meta=META, steps=steps, shard_size=shard_size, device="cpu")


@pytest.mark.parametrize("steps,shard_size", [(8, 4), (10, 4), (3, 4), (16, 4)])
def test_build_then_read_roundtrip(tmp_path, steps, shard_size):
    _sampler(tmp_path, FakeBase(steps), steps, shard_size).build()
    collected = list(_sampler(tmp_path, Exploding(), steps, shard_size))

    assert len(collected) == steps
    for i, (acts, batch) in enumerate(collected):
        assert torch.equal(acts, torch.full_like(acts, float(i)))
        assert torch.equal(batch["input_ids"], torch.full_like(batch["input_ids"], 1000 + i))
        # BOS-sink at pos 0 is zeroed by ``__iter__``; the rest carries the original (i % 2) value.
        assert torch.equal(batch["attention_mask"][:, 0], torch.zeros_like(batch["attention_mask"][:, 0]))
        assert torch.equal(batch["attention_mask"][:, 1:], torch.full_like(batch["attention_mask"][:, 1:], i % 2))

    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["total_steps"] == steps and manifest["shard_size"] == shard_size


def test_iter_zeros_bos_sink(tmp_path):
    """``CachedSampler.__iter__`` zeros ``attention_mask[:, 0]`` so consumers don't have to."""
    _sampler(tmp_path, FakeBase(2), steps=2).build()
    for _, batch in _sampler(tmp_path, Exploding(), steps=2):
        assert (batch["attention_mask"][:, 0] == 0).all()


def test_mu_property_matches_manifest(tmp_path):
    """``CachedSampler.mu`` reads the centroid from the manifest written at build time."""
    _sampler(tmp_path, FakeBase(4), steps=4).build()
    sampler = CachedSampler(path=tmp_path, device="cpu")
    manifest_mu = json.loads((tmp_path / "manifest.json").read_text())["mu"]
    assert torch.equal(sampler.mu, torch.tensor(manifest_mu))


def test_iter_without_cache_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        list(_sampler(tmp_path, Exploding(), steps=4))


def test_build_skips_when_manifest_exists(tmp_path):
    _sampler(tmp_path, FakeBase(4), steps=4).build()
    _sampler(tmp_path, Exploding(), steps=4).build()                       # must not re-iterate base


def test_open_validates_hook(tmp_path):
    """The structural guarantee against the hook-target bug — must reject mismatched layer or target."""
    _sampler(tmp_path, FakeBase(4), steps=4).build()

    CachedSampler.open(tmp_path, layer=0, hook_target="mlp", device="cpu")
    with pytest.raises(RuntimeError, match="layer=99"):
        CachedSampler.open(tmp_path, layer=99, hook_target="mlp", device="cpu")
    with pytest.raises(RuntimeError, match="target='layer'"):
        CachedSampler.open(tmp_path, layer=0, hook_target="layer", device="cpu")
