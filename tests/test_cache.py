"""CachedSampler build/read roundtrip and validation edge cases."""

import json

import pandas as pd
import pytest
import torch

from autoencoders.utils.cache import CachedSampler


class FakeBase:
    """Yields deterministic (acts, {'input_ids', 'attention_mask'}) per step."""

    def __init__(self, n_steps: int, batch: int = 2, seq: int = 4, dim: int = 8, device: str = "cpu"):
        self.n_steps, self.batch, self.seq, self.dim, self.device = n_steps, batch, seq, dim, device

    def __iter__(self):
        for i in range(self.n_steps):
            acts = torch.full((self.batch, self.seq, self.dim), float(i), device=self.device)
            mask = torch.full((self.batch, self.seq), i % 2, dtype=torch.int64, device=self.device)
            ids = torch.full((self.batch, self.seq), 1000 + i, dtype=torch.int64, device=self.device)
            yield acts, {"input_ids": ids, "attention_mask": mask}


class Exploding:
    def __iter__(self):
        raise AssertionError("base must not be iterated")


META = {"model_name": "fake", "hook_layer": 0, "hook_target": "mlp"}


def _sampler(path, base, steps, shard_size=4, meta=META):
    return CachedSampler(base=base, path=path, meta=meta, steps=steps, shard_size=shard_size, device="cpu")


@pytest.mark.parametrize("steps,shard_size", [(8, 4), (10, 4), (3, 4), (16, 4)])
def test_build_then_read_roundtrip(tmp_path, steps, shard_size):
    _sampler(tmp_path, FakeBase(steps), steps, shard_size).build()

    collected = list(_sampler(tmp_path, Exploding(), steps, shard_size))
    assert len(collected) == steps
    for i, (acts, batch) in enumerate(collected):
        assert torch.equal(acts, torch.full_like(acts, float(i)))
        assert torch.equal(batch["attention_mask"], torch.full_like(batch["attention_mask"], i % 2))

    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["complete"] is True
    assert manifest["total_steps"] == steps
    assert manifest["shard_size"] == shard_size


def test_provenance_feather(tmp_path):
    steps, batch, seq = 4, 2, 4
    _sampler(tmp_path, FakeBase(steps, batch=batch, seq=seq), steps, shard_size=2).build()

    df = pd.read_feather(tmp_path / "provenance.feather")
    assert list(df.columns) == ["step", "batch_idx", "position", "token_id", "attention_mask"]
    assert len(df) == steps * batch * seq

    for i in range(steps):
        row = df[(df["step"] == i) & (df["batch_idx"] == 0) & (df["position"] == 0)].iloc[0]
        assert row["token_id"] == 1000 + i
        assert row["attention_mask"] == i % 2


def test_iter_without_cache_raises(tmp_path):
    with pytest.raises(RuntimeError, match="no activation cache"):
        list(_sampler(tmp_path, Exploding(), steps=4))


def test_build_skips_when_complete(tmp_path):
    _sampler(tmp_path, FakeBase(4), steps=4).build()
    _sampler(tmp_path, Exploding(), steps=4).build()  # must not re-iterate base


def test_meta_mismatch_raises(tmp_path):
    _sampler(tmp_path, FakeBase(4), steps=4).build()

    bad = _sampler(tmp_path, FakeBase(4), steps=4, meta={**META, "hook_layer": 99})
    with pytest.raises(RuntimeError, match="hook_layer"):
        bad.build()
    with pytest.raises(RuntimeError, match="hook_layer"):
        list(bad)


def test_insufficient_steps_raises(tmp_path):
    _sampler(tmp_path, FakeBase(4), steps=4).build()

    bigger = _sampler(tmp_path, FakeBase(4), steps=8)
    with pytest.raises(RuntimeError, match="has 4 steps, need 8"):
        bigger.build()
    with pytest.raises(RuntimeError, match="has 4 steps, need 8"):
        list(bigger)


def test_partial_cache_rebuilds(tmp_path):
    _sampler(tmp_path, FakeBase(4), steps=4).build()

    manifest = json.loads((tmp_path / "manifest.json").read_text())
    manifest["complete"] = False
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))

    _sampler(tmp_path, FakeBase(4), steps=4).build()
    assert json.loads((tmp_path / "manifest.json").read_text())["complete"] is True


def test_incomplete_manifest_iter_raises(tmp_path):
    _sampler(tmp_path, FakeBase(4), steps=4).build()

    manifest = json.loads((tmp_path / "manifest.json").read_text())
    manifest["complete"] = False
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))

    with pytest.raises(RuntimeError, match="incomplete"):
        list(_sampler(tmp_path, Exploding(), steps=4))
