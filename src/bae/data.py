"""Disk-cache reader + shuffled-shard writer. Both modality-agnostic.

* :class:`Activations` reads a directory of shards built by some ``bae/cli/extract*.py``
  script. Yields ``(acts, seq_idx, pos)`` chunks of ``batch_size × sequence_length``
  tokens. Optional kwargs (``model_name`` / ``layer`` / ``hook`` / ``dataset`` /
  ``subset`` / ``seq_len``) cross-check against the manifest at iter time — mismatch
  raises.

* :func:`write_shards` takes any iterator of ``(acts, seq_idx, pos[, ids])`` tensors,
  buffers ``2·shard_size`` worth, drains in shuffled halves, dumps
  ``shard_NNNN.safetensors`` + ``manifest.json``. When the source yields 4-tuples the
  fourth column is concatenated into ``sequences.safetensors`` for hover-text provenance.

Live extraction lives in ``src/bae/cli/extract.py`` — a thin HF script that calls
``write_shards`` directly. Copy it for a new modality.
"""
import json
import pathlib
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cached_property
from itertools import islice

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import Tensor
from tqdm import tqdm

COLUMNS = ("acts", "seq_idx", "pos")


@dataclass
class Activations:
    """Disk-cache reader, modality-agnostic. ``path`` is required; the cache must have
    been written by some ``cli/extract*.py`` (manifest + shards). Optional fields
    cross-check the manifest at ``__iter__`` time; any mismatch crashes loudly."""
    path: pathlib.Path
    model_name: str | None = None
    layer: int | None = None
    hook: str | None = None
    dataset: str | None = None
    subset: str | None = None
    seq_len: int | None = None
    batch_size: int = 32

    def __post_init__(self):
        self.path = pathlib.Path(self.path)

    def __iter__(self) -> Iterator[tuple[Tensor, Tensor, Tensor]]:
        manifest = json.loads((self.path / "manifest.json").read_text())
        for key, want in (("model_name", self.model_name), ("layer", self.layer),
                          ("hook", self.hook), ("dataset_name", self.dataset),
                          ("dataset_subset", self.subset), ("sequence_length", self.seq_len)):
            if want is not None and manifest[key] != want:
                raise RuntimeError(f"cache at {self.path}: {key}={manifest[key]!r} ≠ requested {want!r}")
        chunk = self.batch_size * manifest["sequence_length"]                   # manifest is the truth
        for shard_path in sorted(self.path.glob("shard_*.safetensors")):
            with safe_open(shard_path, framework="pt") as f:
                cols = [f.get_tensor(k) for k in COLUMNS]
            n = cols[0].shape[0] - cols[0].shape[0] % chunk
            for i in range(0, n, chunk):
                yield tuple(t[i:i + chunk] for t in cols)

    @cached_property
    def total_tokens(self) -> int:
        return json.loads((self.path / "manifest.json").read_text())["total_tokens"]

    @cached_property
    def sequences(self) -> Tensor:
        with safe_open(self.path / "sequences.safetensors", framework="pt") as f:
            return f.get_tensor("sequences")


def write_shards(path: pathlib.Path, source: Iterator[tuple[Tensor, ...]], *,
                 meta: dict, steps: int, seed: int = 0, shard_size: int = 262144) -> None:
    """Pull ``steps`` yields from ``source``, buffer + shuffle into shards of ``shard_size``
    tokens, write ``manifest.json`` last (atomicity: a partial extract leaves no manifest).

    Source yields either 3-tuples ``(acts, seq_idx, pos)`` or 4-tuples
    ``(acts, seq_idx, pos, ids)``. The 4th column, if present, is concatenated and saved
    as ``sequences.safetensors`` for downstream hover-text provenance.

    Shuffle realisation: a buffer of ``2·shard_size`` tokens is drained in halves so each
    shard mixes tokens from multiple source yields; the residue carries into the next."""
    path.mkdir(parents=True, exist_ok=True)
    rng = torch.Generator().manual_seed(seed)
    bufs: dict[str, list[Tensor]] = {k: [] for k in COLUMNS}
    sequences: list[Tensor] = []
    idx, n_total = 0, 0

    def buffered() -> int:
        return sum(t.shape[0] for t in bufs["acts"])

    def flush(n: int) -> None:
        nonlocal idx, bufs, n_total
        cat = {k: torch.cat(v) for k, v in bufs.items()}
        perm = torch.randperm(cat["acts"].shape[0], generator=rng)
        out, keep = perm[:n], perm[n:]
        save_file({k: t[out].contiguous() for k, t in cat.items()}, path / f"shard_{idx:04d}.safetensors")
        bufs = {k: [t[keep]] for k, t in cat.items()}
        n_total += n
        idx += 1

    for tensors in tqdm(islice(source, steps), total=steps, desc="caching"):
        acts, seq_idx, pos, *rest = tensors
        for k, t in zip(COLUMNS, (acts, seq_idx, pos), strict=True):
            bufs[k].append(t.cpu())
        if rest:
            sequences.append(rest[0].cpu().int())
        while buffered() >= 2 * shard_size:
            flush(shard_size)
    while buffered() > 0:
        flush(min(buffered(), shard_size))

    if sequences:
        save_file({"sequences": torch.cat(sequences)}, path / "sequences.safetensors")

    (path / "manifest.json").write_text(json.dumps(
        {**meta, "seed": seed, "shard_size": shard_size,
         "total_steps": steps, "total_tokens": n_total}, indent=2))
