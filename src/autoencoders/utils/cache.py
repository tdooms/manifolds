"""Token-flat activation cache: ``(n, d_model)`` acts plus ``(seq_idx, pos)`` provenance per
token. Source-token text lives in ``sequences.safetensors`` (loaded lazily as ``cache.sequences``).
Writer uses a shuffle buffer with partial flush so shards span a wide source-time window —
downstream batches are well-mixed without per-step shuffling.
"""
import json
import pathlib
from dataclasses import dataclass, field

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from tqdm import tqdm

COLUMNS = ("acts", "seq_idx", "pos")


@dataclass
class Cache:
    """Iterable view over a sharded token-flat cache."""
    path: pathlib.Path
    batch_size: int
    model_name: str | None = None
    layer: int | None = None
    hook_target: str | None = None

    def __post_init__(self):
        self.path = pathlib.Path(self.path)
        self._sequences = None

    @property
    def sequences(self) -> torch.Tensor:
        """Source token-id table indexed by ``(seq_idx, pos)``. Lazy-loaded once."""
        if self._sequences is None:
            with safe_open(self.path / "sequences.safetensors", framework="pt") as f:
                self._sequences = f.get_tensor("sequences")
        return self._sequences

    def __iter__(self):
        manifest = json.loads((self.path / "manifest.json").read_text())
        for key, want in (("model_name", self.model_name),
                          ("hook_layer", self.layer),
                          ("hook_target", self.hook_target)):
            if want is not None and manifest[key] != want:
                raise RuntimeError(f"cache at {self.path}: {key}={manifest[key]!r} ≠ requested {want!r}")

        bufs = {k: [] for k in COLUMNS}
        n = 0
        for shard_path in sorted(self.path.glob("shard_*.safetensors")):
            with safe_open(shard_path, framework="pt") as shard:
                for k in COLUMNS:
                    bufs[k].append(shard.get_tensor(k))
                n += bufs["acts"][-1].shape[0]
                while n >= self.batch_size:
                    cat = {k: torch.cat(v, dim=0) for k, v in bufs.items()}
                    yield tuple(cat[k][:self.batch_size] for k in COLUMNS)
                    bufs = {k: [v[self.batch_size:]] for k, v in cat.items()}
                    n -= self.batch_size


@dataclass
class CacheWriter:
    """Streams ``(acts, seq_idx, pos)`` from a source into shuffled shards."""
    path: pathlib.Path
    meta: dict = field(default_factory=dict)
    buffer_size: int = 524288                                               # ~1 GB at d_model=1024 bf16
    flush_size: int = 262144                                                # 50% turnover per flush
    seed: int = 0

    def __post_init__(self):
        self.path = pathlib.Path(self.path)
        assert self.flush_size <= self.buffer_size

    def write(self, source, *, steps: int, sequences: list[torch.Tensor] | None = None) -> None:
        """Manifest is written LAST so ``manifest.json`` existing = cache complete; a partial
        extract leaves shards without a manifest, and a rerun starts fresh.
        """
        if (self.path / "manifest.json").exists():
            return
        self.path.mkdir(parents=True, exist_ok=True)
        rng = torch.Generator().manual_seed(self.seed)

        bufs = {k: [] for k in COLUMNS}
        idx, mu_sum, mu_count = 0, 0.0, 0

        def buffered_size():
            return sum(t.shape[0] for t in bufs["acts"])

        def flush(n: int):
            nonlocal idx, bufs
            cat = {k: torch.cat(v, dim=0) for k, v in bufs.items()}
            perm = torch.randperm(cat["acts"].shape[0], generator=rng)
            out, keep = perm[:n], perm[n:]
            save_file({k: v[out].contiguous() for k, v in cat.items()},
                      self.path / f"shard_{idx:04d}.safetensors")
            bufs = {k: [v[keep]] for k, v in cat.items()}
            idx += 1

        for _, tensors in tqdm(zip(range(steps), source), total=steps, desc="caching activations"):
            for k, t in zip(COLUMNS, tensors):
                bufs[k].append(t.cpu())
            mu_sum += bufs["acts"][-1].float().sum(0)
            mu_count += bufs["acts"][-1].shape[0]

            while buffered_size() >= self.buffer_size:
                flush(self.flush_size)

        if buffered_size() > 0:
            flush(buffered_size())

        if sequences is not None:
            save_file({"sequences": torch.cat(sequences, dim=0)}, self.path / "sequences.safetensors")

        (self.path / "manifest.json").write_text(json.dumps(
            {**self.meta, "buffer_size": self.buffer_size, "flush_size": self.flush_size,
             "seed": self.seed, "total_steps": steps, "total_tokens": int(mu_count),
             "mu": (mu_sum / mu_count).tolist()}, indent=2))
