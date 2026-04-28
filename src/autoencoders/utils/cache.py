"""Activation cache stored as ``shard_NNNN.safetensors`` + ``manifest.json``.

Read::

    for acts, batch in Cache(path, batch_size=B, model_name=…, layer=L, hook_target=T):
        ...

Write::

    CacheWriter(path, meta={..., "batch_size": B}).write(source, steps=N)

Each shard is mmapped via ``safetensors.safe_open`` and indexed lazily, so iteration only
materialises one ``(batch, seq, d)`` slice at a time. Iteration is rebatch-aware
(``batch_size`` may differ from the build-time batch); the BOS-sink at column 0 of every
sequence is zeroed once at write time.

When ``model_name`` / ``layer`` / ``hook_target`` are supplied to ``Cache``, the manifest's
matching field must equal the requested value — otherwise iteration raises ``RuntimeError``.
"""
import json
import pathlib
from dataclasses import dataclass, field

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from tqdm import tqdm


@dataclass
class Cache:
    """Iterable view over a sharded activation cache."""
    path: pathlib.Path
    batch_size: int | None = None
    model_name: str | None = None
    layer: int | None = None
    hook_target: str | None = None

    def __post_init__(self):
        self.path = pathlib.Path(self.path)

    def __iter__(self):
        manifest = json.loads((self.path / "manifest.json").read_text())
        for key, want in (("model_name", self.model_name),
                          ("hook_layer", self.layer),
                          ("hook_target", self.hook_target)):
            if want is not None and manifest[key] != want:
                raise RuntimeError(f"cache at {self.path}: {key}={manifest[key]!r} ≠ requested {want!r}")
        bs = self.batch_size or manifest["batch_size"]
        acts_buf, ids_buf, mask_buf, n = [], [], [], 0
        for shard_path in sorted(self.path.glob("shard_*.safetensors")):
            with safe_open(shard_path, framework="pt") as shard:
                acts_slice = shard.get_slice("acts")
                ids_slice = shard.get_slice("input_ids")
                mask_slice = shard.get_slice("attention_mask")
                for i in range(acts_slice.get_shape()[0]):
                    acts_buf.append(acts_slice[i])
                    ids_buf.append(ids_slice[i])
                    mask_buf.append(mask_slice[i])
                    n += acts_buf[-1].shape[0]
                    while n >= bs:
                        acts = torch.cat(acts_buf, dim=0)
                        ids = torch.cat(ids_buf, dim=0)
                        mask = torch.cat(mask_buf, dim=0)
                        yield acts[:bs], {"input_ids": ids[:bs], "attention_mask": mask[:bs]}
                        acts_buf, ids_buf, mask_buf = [acts[bs:]], [ids[bs:]], [mask[bs:]]
                        n -= bs


@dataclass
class CacheWriter:
    """Streams an activation source into a sharded ``Cache``.

    ``write(source, steps=N)`` consumes ``N`` items from ``source`` (any iterable yielding
    ``(acts, {input_ids, attention_mask})``), shards them, accumulates the activation centroid,
    and writes ``manifest.json``. Idempotent: ``write`` returns immediately if the manifest exists.
    """
    path: pathlib.Path
    meta: dict = field(default_factory=dict)
    shard_size: int = 128

    def __post_init__(self):
        self.path = pathlib.Path(self.path)

    def write(self, source, *, steps: int) -> None:
        if (self.path / "manifest.json").exists():
            return
        self.path.mkdir(parents=True, exist_ok=True)

        buf: list[dict] = []
        idx, mu_sum, mu_count = 0, 0.0, 0
        for _, (acts, batch) in tqdm(zip(range(steps), source), total=steps, desc="caching activations"):
            sample = {
                "acts": acts.cpu(),
                "input_ids": batch["input_ids"].cpu(),
                "attention_mask": batch["attention_mask"].cpu(),
            }
            sample["attention_mask"][:, 0] = 0                                  # drop attention sink at pos 0
            valid = sample["attention_mask"].bool()
            x = sample["acts"][valid].float()
            mu_sum += x.sum(0)
            mu_count += x.shape[0]

            buf.append(sample)
            if len(buf) == self.shard_size:
                save_file({k: torch.stack([s[k] for s in buf]) for k in buf[0]},
                          self.path / f"shard_{idx:04d}.safetensors")
                buf, idx = [], idx + 1
        if buf:
            save_file({k: torch.stack([s[k] for s in buf]) for k in buf[0]},
                      self.path / f"shard_{idx:04d}.safetensors")

        (self.path / "manifest.json").write_text(json.dumps(
            {**self.meta, "shard_size": self.shard_size, "total_steps": steps,
             "mu": (mu_sum / mu_count).tolist()}, indent=2))
