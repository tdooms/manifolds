"""Cache + CacheWriter roundtrip + manifest validation."""
import json

import pytest
import torch

from autoencoders.utils.cache import Cache, CacheWriter


class FakeBase:
    """Yields deterministic (acts, {'input_ids','attention_mask'}) per build-step."""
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


META = {"model_name": "fake", "hook_layer": 0, "hook_target": "mlp", "batch_size": 2}


@pytest.mark.parametrize("steps,shard_size", [(8, 4), (10, 4), (3, 4), (16, 4)])
def test_build_then_read_roundtrip(tmp_path, steps, shard_size):
    """Cache yields one (batch, seq, *) tensor per build-step, in order."""
    base = FakeBase(steps)
    CacheWriter(tmp_path, meta=META, shard_size=shard_size).write(base, steps=steps)

    collected = list(Cache(tmp_path))
    assert len(collected) == steps
    for i, (acts, batch) in enumerate(collected):
        assert acts.shape == (base.batch, base.seq, base.dim)
        assert torch.equal(acts, torch.full_like(acts, float(i)))
        assert torch.equal(batch["input_ids"], torch.full_like(batch["input_ids"], 1000 + i))
        # BOS-sink at pos 0 is zeroed at build-time; the rest carries the original (i % 2) value.
        assert torch.equal(batch["attention_mask"][:, 0], torch.zeros_like(batch["attention_mask"][:, 0]))
        assert torch.equal(batch["attention_mask"][:, 1:], torch.full_like(batch["attention_mask"][:, 1:], i % 2))

    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["total_steps"] == steps and manifest["shard_size"] == shard_size


def test_iter_zeros_bos_sink(tmp_path):
    """BOS-sink at column 0 of every yielded attention_mask is zero."""
    CacheWriter(tmp_path, meta=META, shard_size=4).write(FakeBase(2), steps=2)
    for _, batch in Cache(tmp_path):
        assert torch.all(batch["attention_mask"][:, 0] == 0)


def test_mu_in_manifest(tmp_path):
    """``mu`` is written to the manifest and matches the streaming centroid over masked tokens."""
    CacheWriter(tmp_path, meta=META, shard_size=4).write(FakeBase(4), steps=4)
    mu = torch.tensor(json.loads((tmp_path / "manifest.json").read_text())["mu"])
    # FakeBase: only odd-indexed steps have mask=1; their acts are constant float(i) over (batch, seq, dim).
    # After zeroing col 0: (seq-1)*batch tokens per odd step contribute float(i)·ones(dim).
    # Mean over 1+3 = 2.0 per dim.
    assert torch.allclose(mu, torch.full((8,), 2.0))


def test_iter_without_cache_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        list(Cache(tmp_path))


def test_build_skips_when_manifest_exists(tmp_path):
    """Idempotent: a second ``write`` must not iterate the source."""
    CacheWriter(tmp_path, meta=META, shard_size=4).write(FakeBase(4), steps=4)
    CacheWriter(tmp_path, meta=META, shard_size=4).write(Exploding(), steps=4)


def test_validates_manifest_fields(tmp_path):
    """Mismatched model_name / layer / hook_target raise on iter."""
    CacheWriter(tmp_path, meta=META, shard_size=4).write(FakeBase(4), steps=4)

    list(Cache(tmp_path, model_name="fake", layer=0, hook_target="mlp"))            # all match — fine
    with pytest.raises(RuntimeError, match="model_name"):
        list(Cache(tmp_path, model_name="other"))
    with pytest.raises(RuntimeError, match="hook_layer"):
        list(Cache(tmp_path, layer=99))
    with pytest.raises(RuntimeError, match="hook_target"):
        list(Cache(tmp_path, hook_target="layer"))


@pytest.mark.parametrize("read_bs,expected_steps", [(2, 8), (4, 4), (8, 2), (1, 16), (3, 5)])
def test_iter_rebatches_to_requested_batch_size(tmp_path, read_bs, expected_steps):
    """``batch_size`` rebatches across consecutive build-steps; partial trailing batch is dropped."""
    base = FakeBase(8)                                                          # batch=2, 8 steps → 16 sequences
    CacheWriter(tmp_path, meta=META, shard_size=4).write(base, steps=8)

    yields = list(Cache(tmp_path, batch_size=read_bs))
    assert len(yields) == expected_steps
    for acts, batch in yields:
        assert acts.shape == (read_bs, base.seq, base.dim)
        assert batch["input_ids"].shape == (read_bs, base.seq)
        assert batch["attention_mask"].shape == (read_bs, base.seq)
