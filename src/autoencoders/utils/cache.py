"""Token-flat activation source. One class, two modes.

* ``Activations(path=...)`` reads pre-extracted shards. Manifest fields the caller passes
  (``model_name``, ``layer``, …) validate against the cache; mismatch raises.
* ``Activations(model_name=..., layer=..., hook=..., dataset=..., subset=..., ...)``
  streams from the base model on the fly. ``__iter__`` yields per-LLM-batch.

Both modes yield ``(acts, seq_idx, pos)`` token-flat with BOS / pad dropped — same
contract everywhere. ``Activations.write(path, steps)`` runs the live source and dumps
``shard_*`` + ``sequences`` + ``manifest.json``; the live ``input_ids`` flow into the
sequences table without surfacing in the public iterator.

LM dataset provenance for a trained AE is a plain dict ``{"model_name", "layer", "hook"}``
saved as ``source.json`` next to ``config.json``. The save-base path is
``<model_name>.lower().split('/')[-1] + f"-l{layer:02d}-{hook}"`` — kept as an inline
f-string at the 4-5 call sites that need it.
"""
import json
import pathlib
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cached_property
from itertools import islice

import torch
from datasets import load_dataset
from safetensors import safe_open
from safetensors.torch import save_file
from torch import Tensor
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from autoencoders.utils.hooks import Hooked, hook_module

COLUMNS = ("acts", "seq_idx", "pos")


@dataclass
class Activations:
    """Token-flat ``(acts, seq_idx, pos)`` batches from disk shards or a live model.
    Same kwargs in both modes — ``path`` set ⇒ disk reader (validates manifest);
    ``path`` None ⇒ live streamer. Live-mode fields (``model_name``, ``layer``, ``hook``,
    ``dataset``, ``subset``, ``seq_len``) crash loudly if missing — there are no fallbacks."""
    path: pathlib.Path | None = None
    model_name: str | None = None
    layer: int | None = None
    hook: str | None = None
    dataset: str | None = None
    subset: str | None = None
    seq_len: int | None = None
    batch_size: int = 32
    seed: int = 0

    def __post_init__(self):
        self.path = pathlib.Path(self.path) if self.path else None

    def __iter__(self) -> Iterator[tuple[Tensor, Tensor, Tensor]]:
        if self.path:
            return self._disk()
        return ((a, s, p) for a, s, p, _ in self._live())                   # strip ids from public iter

    @cached_property
    def total_tokens(self) -> int:
        return json.loads((self.path / "manifest.json").read_text())["total_tokens"]

    @cached_property
    def sequences(self) -> Tensor:
        with safe_open(self.path / "sequences.safetensors", framework="pt") as f:
            return f.get_tensor("sequences")

    def _disk(self) -> Iterator[tuple[Tensor, Tensor, Tensor]]:
        manifest = json.loads((self.path / "manifest.json").read_text())
        for key, want in (("model_name", self.model_name), ("layer", self.layer),
                          ("hook", self.hook), ("dataset_name", self.dataset),
                          ("dataset_subset", self.subset), ("sequence_length", self.seq_len)):
            if want is not None and manifest[key] != want:
                raise RuntimeError(f"cache at {self.path}: {key}={manifest[key]!r} ≠ requested {want!r}")
        chunk = self.batch_size * manifest["sequence_length"]               # manifest is the truth
        for shard_path in sorted(self.path.glob("shard_*.safetensors")):
            with safe_open(shard_path, framework="pt") as f:
                cols = [f.get_tensor(k) for k in COLUMNS]
            n = cols[0].shape[0] - cols[0].shape[0] % chunk
            for i in range(0, n, chunk):
                yield tuple(t[i:i + chunk] for t in cols)

    def _live(self) -> Iterator[tuple[Tensor, Tensor, Tensor, Tensor]]:
        """Internal 4-tuple stream — yields ``(acts, seq_idx, pos, ids)``. ``__iter__`` strips
        ids; ``write`` siphons them into the sequences table. No sidechannel."""
        tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        if tokenizer.pad_token is None:                                     # Llama et al. ship without one
            tokenizer.pad_token = tokenizer.eos_token
        model = torch.compile(AutoModelForCausalLM.from_pretrained(
            self.model_name, dtype="auto", device_map="auto").eval())
        hooked = Hooked(model, hook_module(model, self.layer, self.hook))

        ds = (load_dataset(self.dataset, name=self.subset, split="train", streaming=True)
              .shuffle(seed=self.seed, buffer_size=10_000)
              .map(lambda b: tokenizer(b["text"], truncation=True, padding="max_length",
                                       max_length=self.seq_len), batched=True)
              .select_columns(["input_ids", "attention_mask"])
              .with_format("torch"))

        seq_offset = 0
        for batch in ds.iter(batch_size=self.batch_size):
            with torch.no_grad():
                ids = batch["input_ids"].to(hooked.device, non_blocking=True)
                attn = batch["attention_mask"].to(hooked.device, non_blocking=True)
                acts = hooked(input_ids=ids, attention_mask=attn)
                mask = attn.bool()
                mask[:, 0] = False                                          # drop BOS
                b, t = ids.shape
                seq_idx = (torch.arange(b, device=hooked.device) + seq_offset)[:, None].expand(b, t)
                pos = torch.arange(t, device=hooked.device)[None, :].expand(b, t)
                seq_offset += b
            yield acts[mask], seq_idx[mask], pos[mask], ids

    def write(self, path: pathlib.Path, *, steps: int, shard_size: int = 262144) -> None:
        """Run the live source for ``steps`` LLM batches and dump shards + sequences + manifest."""
        sequences: list[Tensor] = []
        def stream():
            for acts, seq_idx, pos, ids in self._live():
                sequences.append(ids.cpu().int())
                yield acts, seq_idx, pos
        meta = {"model_name": self.model_name, "layer": self.layer, "hook": self.hook,
                "dataset_name": self.dataset, "dataset_subset": self.subset,
                "sequence_length": self.seq_len}
        write_shards(path, stream(), meta=meta, steps=steps, seed=self.seed,
                     shard_size=shard_size, sequences=sequences)


def write_shards(path: pathlib.Path, source: Iterator[tuple[Tensor, ...]], *,
                 meta: dict, steps: int, seed: int = 0,
                 shard_size: int = 262144, sequences: list[Tensor] | None = None) -> None:
    """Pull ``steps`` yields from ``source``, buffer + shuffle into shards of ``shard_size``
    tokens, write ``manifest.json`` last (atomicity: a partial extract leaves no manifest).

    Shuffle realisation: a buffer of ``2·shard_size`` tokens is drained in halves so each
    shard mixes tokens from multiple source yields; the residue carries into the next."""
    path.mkdir(parents=True, exist_ok=True)
    rng = torch.Generator().manual_seed(seed)
    bufs: dict[str, list[Tensor]] = {k: [] for k in COLUMNS}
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
        for k, t in zip(COLUMNS, tensors[:3]):
            bufs[k].append(t.cpu())
        while buffered() >= 2 * shard_size:
            flush(shard_size)
    while buffered() > 0:
        flush(min(buffered(), shard_size))

    if sequences is not None:
        save_file({"sequences": torch.cat(sequences).cpu().int()}, path / "sequences.safetensors")

    (path / "manifest.json").write_text(json.dumps(
        {**meta, "seed": seed, "shard_size": shard_size,
         "total_steps": steps, "total_tokens": n_total}, indent=2))
