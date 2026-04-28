"""Cache + CacheWriter: token-flat shards, shuffle-buffer conservation, manifest validation."""
import json

import pytest
import torch
from safetensors import safe_open

from autoencoders.utils.cache import Cache, CacheWriter


class FakeSource:
    """Yields ``(acts, seq_idx, pos)`` per build-step. ``(seq_idx, pos)`` is unique per token,
    so set-equality on the pair verifies conservation across shuffle."""
    def __init__(self, n_steps: int, batch: int = 4, dim: int = 8):
        self.n_steps, self.batch, self.dim = n_steps, batch, dim

    def __iter__(self):
        for i in range(self.n_steps):
            yield (torch.full((self.batch, self.dim), float(i)),
                   torch.full((self.batch,), i, dtype=torch.int64),
                   torch.arange(self.batch, dtype=torch.int64))

    @property
    def total_tokens(self):
        return self.n_steps * self.batch


META = {"model_name": "fake", "hook_layer": 0, "hook_target": "mlp", "batch_size": 4}


def _read_provenance(path):
    seen = set()
    for shard in sorted(path.glob("shard_*.safetensors")):
        with safe_open(shard, framework="pt") as s:
            seen.update(zip(s.get_tensor("seq_idx").tolist(), s.get_tensor("pos").tolist()))
    return seen


def test_conservation(tmp_path):
    """Every (seq_idx, pos) from the source appears in exactly one shard."""
    src = FakeSource(n_steps=20, batch=4)
    CacheWriter(tmp_path, meta=META, buffer_size=16, flush_size=8).write(src, steps=20)

    expected = {(i, j) for i in range(src.n_steps) for j in range(src.batch)}
    assert _read_provenance(tmp_path) == expected


def test_shuffle_is_nontrivial(tmp_path):
    """With a buffer that fills mid-stream, output order is not the input order."""
    src = FakeSource(n_steps=20, batch=4)
    CacheWriter(tmp_path, meta=META, buffer_size=16, flush_size=8, seed=0).write(src, steps=20)

    # Concatenated acts in shard-order; should not equal arrival-order [0,0,0,0, 1,1,1,1, ...].
    out = []
    for shard in sorted(tmp_path.glob("shard_*.safetensors")):
        with safe_open(shard, framework="pt") as s:
            out.append(s.get_tensor("acts")[:, 0])
    out = torch.cat(out).tolist()
    arrival = [float(i) for i in range(src.n_steps) for _ in range(src.batch)]
    assert out != arrival


def test_seed_reproducible(tmp_path):
    """Same seed ⇒ identical shard layout (same shuffle realisation)."""
    a, b = tmp_path / "a", tmp_path / "b"
    CacheWriter(a, meta=META, buffer_size=16, flush_size=8, seed=42).write(FakeSource(20), steps=20)
    CacheWriter(b, meta=META, buffer_size=16, flush_size=8, seed=42).write(FakeSource(20), steps=20)
    for sa, sb in zip(sorted(a.glob("shard_*.safetensors")), sorted(b.glob("shard_*.safetensors"))):
        with safe_open(sa, framework="pt") as fa, safe_open(sb, framework="pt") as fb:
            for k in ("acts", "seq_idx", "pos"):
                assert torch.equal(fa.get_tensor(k), fb.get_tensor(k))


def test_manifest_records_total_tokens_and_seed(tmp_path):
    src = FakeSource(n_steps=8, batch=4)
    CacheWriter(tmp_path, meta=META, buffer_size=16, flush_size=8, seed=7).write(src, steps=8)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["total_tokens"] == src.total_tokens
    assert manifest["seed"] == 7
    assert manifest["buffer_size"] == 16
    assert manifest["flush_size"] == 8


def test_iter_yields_3_tuple(tmp_path):
    """Reader yields (acts, seq_idx, pos), each parallel along dim 0."""
    CacheWriter(tmp_path, meta=META, buffer_size=8, flush_size=4).write(FakeSource(8), steps=8)
    batches = list(Cache(tmp_path, batch_size=4))
    for a, s, p in batches:
        assert a.shape == (4, 8) and s.shape == p.shape == (4,)
    n_yielded = sum(a.shape[0] for a, *_ in batches)
    assert n_yielded == 32 - (32 % 4)


def test_iter_without_cache_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        list(Cache(tmp_path, batch_size=2))


def test_rerun_appends_to_existing_cache(tmp_path):
    """A second ``write`` adds new shards and updates the manifest cumulatively."""
    class Shifted(FakeSource):
        def __iter__(self):
            for i in range(self.n_steps):
                yield (torch.full((self.batch, self.dim), float(100 + i)),
                       torch.full((self.batch,), 100 + i, dtype=torch.int64),
                       torch.arange(self.batch, dtype=torch.int64))

    CacheWriter(tmp_path, meta=META, buffer_size=8, flush_size=4).write(FakeSource(4), steps=4)
    CacheWriter(tmp_path, meta=META, buffer_size=8, flush_size=4).write(Shifted(4), steps=4)

    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["total_steps"] == 8
    assert manifest["total_tokens"] == 32                                   # 4+4 steps × batch=4 × 2 runs

    seen = {sid for sid, _ in _read_provenance(tmp_path)}
    assert seen == set(range(4)) | set(range(100, 104))                     # both passes present


def test_validates_manifest_fields(tmp_path):
    CacheWriter(tmp_path, meta=META, buffer_size=8, flush_size=4).write(FakeSource(4), steps=4)
    list(Cache(tmp_path, batch_size=4, model_name="fake", layer=0, hook_target="mlp"))
    with pytest.raises(RuntimeError, match="model_name"):
        list(Cache(tmp_path, batch_size=4, model_name="other"))
    with pytest.raises(RuntimeError, match="hook_layer"):
        list(Cache(tmp_path, batch_size=4, layer=99))
    with pytest.raises(RuntimeError, match="hook_target"):
        list(Cache(tmp_path, batch_size=4, hook_target="layer"))


def test_validation_skips_silently_when_field_is_none(tmp_path):
    """``Cache(path)`` with all match-fields = None skips validation. Documents the contract."""
    CacheWriter(tmp_path, meta=META, buffer_size=8, flush_size=4).write(FakeSource(4), steps=4)
    list(Cache(tmp_path, batch_size=4))                                     # no raise
