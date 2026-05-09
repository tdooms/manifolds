"""Activations + write_shards: token-flat shards, shuffle conservation, manifest validation."""
import json

import pytest
import torch
from safetensors import safe_open

from autoencoders.utils import Activations, write_shards


def fake_source(n_steps: int, batch: int = 4, dim: int = 8):
    """Yields ``(acts, seq_idx, pos)`` per step. Each ``(seq_idx, pos)`` pair is unique
    so set-equality verifies token conservation across shuffle."""
    for i in range(n_steps):
        yield (torch.full((batch, dim), float(i)),
               torch.full((batch,), i, dtype=torch.int64),
               torch.arange(batch, dtype=torch.int64))


META = {"model_name": "fake", "layer": 0, "hook": "mlp",
        "dataset_name": "ds", "dataset_subset": "s", "sequence_length": 2}


def _read_provenance(path):
    seen = set()
    for shard in sorted(path.glob("shard_*.safetensors")):
        with safe_open(shard, framework="pt") as s:
            seen.update(zip(s.get_tensor("seq_idx").tolist(), s.get_tensor("pos").tolist()))
    return seen


def test_conservation(tmp_path):
    """Every (seq_idx, pos) from the source appears in exactly one shard."""
    write_shards(tmp_path, fake_source(20), meta=META, steps=20, shard_size=8)
    expected = {(i, j) for i in range(20) for j in range(4)}
    assert _read_provenance(tmp_path) == expected


def test_shuffle_is_nontrivial(tmp_path):
    """Output order ≠ input order under buffered shuffle."""
    write_shards(tmp_path, fake_source(20), meta=META, steps=20, shard_size=8, seed=0)
    out = []
    for shard in sorted(tmp_path.glob("shard_*.safetensors")):
        with safe_open(shard, framework="pt") as s:
            out.append(s.get_tensor("acts")[:, 0])
    out = torch.cat(out).tolist()
    arrival = [float(i) for i in range(20) for _ in range(4)]
    assert out != arrival


def test_seed_reproducible(tmp_path):
    """Same seed ⇒ identical shard layout."""
    a, b = tmp_path / "a", tmp_path / "b"
    write_shards(a, fake_source(20), meta=META, steps=20, shard_size=8, seed=42)
    write_shards(b, fake_source(20), meta=META, steps=20, shard_size=8, seed=42)
    for sa, sb in zip(sorted(a.glob("shard_*.safetensors")), sorted(b.glob("shard_*.safetensors"))):
        with safe_open(sa, framework="pt") as fa, safe_open(sb, framework="pt") as fb:
            for k in ("acts", "seq_idx", "pos"):
                assert torch.equal(fa.get_tensor(k), fb.get_tensor(k))


def test_manifest_records_total_tokens_and_seed(tmp_path):
    write_shards(tmp_path, fake_source(8), meta=META, steps=8, shard_size=8, seed=7)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["total_tokens"] == 32
    assert manifest["seed"] == 7
    assert manifest["shard_size"] == 8


def test_iter_yields_token_batches(tmp_path):
    """Reader yields chunks of ``batch_size * sequence_length`` tokens from each shard."""
    write_shards(tmp_path, fake_source(8), meta=META, steps=8, shard_size=8)
    batches = list(Activations(path=tmp_path, batch_size=2))                       # 2*2 = 4 tokens/yield
    for a, s, p in batches:
        assert a.shape == (4, 8) and s.shape == p.shape == (4,)


def test_iter_without_cache_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        list(Activations(path=tmp_path / "missing", batch_size=1))


def test_validates_manifest_fields(tmp_path):
    write_shards(tmp_path, fake_source(4), meta=META, steps=4, shard_size=4)
    list(Activations(path=tmp_path, batch_size=1, model_name="fake", layer=0, hook="mlp"))
    with pytest.raises(RuntimeError, match="model_name"):
        list(Activations(path=tmp_path, batch_size=1, model_name="other"))
    with pytest.raises(RuntimeError, match="layer"):
        list(Activations(path=tmp_path, batch_size=1, layer=99))
    with pytest.raises(RuntimeError, match="hook"):
        list(Activations(path=tmp_path, batch_size=1, hook="layer"))


def test_validation_skips_when_unspecified(tmp_path):
    """Reader with no expected fields skips validation entirely."""
    write_shards(tmp_path, fake_source(4), meta=META, steps=4, shard_size=4)
    list(Activations(path=tmp_path, batch_size=1))                                 # no raise
