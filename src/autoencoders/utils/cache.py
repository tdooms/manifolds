"""Token-flat activation sources for training, plus the writer used to populate them.

Two implementations share the same yield contract — ``__iter__`` yields token-flat batches
of ``(acts, seq_idx, pos)`` of size ``batch_size`` tokens, with BOS / pad already dropped:

* :class:`Cache` reads pre-extracted shards from disk (built by ``uv run extract``). Cheap
  per step, large disk footprint, validates the manifest against caller-supplied fields.
* :class:`LiveCache` streams activations from the base model on-the-fly. No disk usage,
  ~2× wall-time per step (extra LLM forward), but enables layer sweeps without caching
  every layer to disk. Lazy model load on first ``__iter__``.

The shared contract makes ``train.py`` agnostic to which source is in use: it can pass
either object into the training loop.

Both ``LiveCache`` and ``CacheWriter`` (used by ``extract.py``) sit on top of the same
:func:`live_source` generator — the model + tokenizer + streaming dataloader + hook
machinery is owned by exactly one place.
"""
import itertools
import json
import pathlib
from collections.abc import Iterator
from dataclasses import dataclass, field

import torch
from datasets import load_dataset
from safetensors import safe_open
from safetensors.torch import save_file
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from autoencoders.utils.hooks import Hooked, hook_module

COLUMNS = ("acts", "seq_idx", "pos")


def live_source(
    *,
    model_name: str,
    layer: int,
    hook: str,
    data_name: str,
    data_subset: str,
    sequence_length: int,
    seq_batch_size: int,
    seed: int = 0,
    seq_offset_start: int = 0,
    skip_samples: int = 0,
) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Per-LLM-batch generator. Yields ``(acts, seq_idx, pos, input_ids)`` tuples with
    BOS/pad already masked out (BOS is dropped explicitly to remove the attention sink).

    Loads the base model, tokenizer, streaming dataloader, and hook ONCE; the caller
    decides what to do with each batch (write to disk vs. buffer for training). Used by
    both :class:`LiveCache` (training) and ``extract.py`` (cache builder), so the model
    setup lives in exactly one place.

    Args:
        model_name: HuggingFace model id (e.g. ``"Qwen/Qwen3.5-0.8B"``).
        layer: 0-indexed transformer block to hook.
        hook: ``"mlp"`` (post-attn residual into MLP) or ``"layer"`` (pre-block residual).
        data_name, data_subset: HuggingFace streaming dataset spec.
        sequence_length: max tokens per sequence (truncation + right-pad).
        seq_batch_size: sequences per LLM forward pass.
        seed: streaming-shuffle buffer seed (deterministic sample order).
        seq_offset_start: starting value for the global ``seq_idx`` counter; pass
            the existing sequences-table length when extending a cache so new
            ``seq_idx`` values don't collide with existing rows.
        skip_samples: drop the first N samples from the (post-shuffle) dataset stream
            before yielding any. Used by extract's append mode to avoid re-extracting
            samples that are already in the cache. Training (LiveCache) leaves this 0.

    Yields:
        ``(acts, seq_idx, pos, input_ids)`` per LLM batch — first three are token-flat
        (mask applied), ``input_ids`` is the un-masked ``(b, t)`` tensor for provenance.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype="auto", device_map="auto")
    model = torch.compile(model)
    hooked = Hooked(model, hook_module(model, layer, hook))

    dataset = load_dataset(data_name, name=data_subset, split="train", streaming=True)
    dataset = dataset.shuffle(seed=seed, buffer_size=10_000)
    if skip_samples > 0:
        dataset = dataset.skip(skip_samples)
    dataset = dataset.map(
        lambda b: tokenizer(b["text"], truncation=True, padding="max_length", max_length=sequence_length),
        batched=True,
    ).select_columns(["input_ids", "attention_mask"]).with_format("torch")
    loader = DataLoader(dataset, batch_size=seq_batch_size, num_workers=4, prefetch_factor=4, pin_memory=True)

    seq_offset = seq_offset_start
    for batch in loader:
        # Scope no_grad TIGHTLY around the LLM forward — yielding inside a
        # `with torch.no_grad()` would suspend the generator with grad globally
        # disabled, breaking the caller's loss.backward() in live training mode.
        with torch.no_grad():
            batch = {k: v.to(hooked.device, non_blocking=True) for k, v in batch.items()}
            acts = hooked(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
            mask = batch["attention_mask"].bool()
            mask[:, 0] = False                                              # drop BOS / attention sink
            b, t = batch["input_ids"].shape
            seq_idx = (torch.arange(b, device=hooked.device) + seq_offset)[:, None].expand(b, t)
            pos = torch.arange(t, device=hooked.device)[None, :].expand(b, t)
            seq_offset += b
            tensors = (acts[mask], seq_idx[mask], pos[mask], batch["input_ids"])
        yield tensors


@dataclass
class Cache:
    """Iterable view over a sharded token-flat cache on disk.

    Pass ``model_name`` / ``layer`` / ``hook`` / ``dataset_name`` /
    ``dataset_subset`` / ``sequence_length`` to validate the cache's manifest against
    your training config — any mismatch raises ``RuntimeError`` on the first ``__iter__``
    so `oops, wrong cache` becomes a fail-fast crash instead of a silent run.
    """
    path: pathlib.Path
    batch_size: int                         # token count per yielded batch
    model_name: str | None = None
    layer: int | None = None
    hook: str | None = None
    dataset_name: str | None = None
    dataset_subset: str | None = None
    sequence_length: int | None = None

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

    @property
    def total_tokens(self) -> int:
        return json.loads((self.path / "manifest.json").read_text())["total_tokens"]

    def __iter__(self):
        manifest = json.loads((self.path / "manifest.json").read_text())
        # Validate every caller-supplied field — any mismatch is a fail-fast crash.
        # ``None`` skips the check for that field (used by callers that don't care).
        for key, want in (
            ("model_name", self.model_name),
            ("layer", self.layer),
            ("hook", self.hook),
            ("dataset_name", self.dataset_name),
            ("dataset_subset", self.dataset_subset),
            ("sequence_length", self.sequence_length),
        ):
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
class LiveCache:
    """On-the-fly activation source: streams ``(acts, seq_idx, pos)`` token-flat batches
    from the base model with no disk cache. Same yield contract as :class:`Cache`.

    Use when caching every layer to disk would be wasteful (e.g. layer sweeps), at the
    cost of an extra LLM forward pass per training step. Each ``__iter__`` call rebuilds
    the streaming dataloader from scratch (streaming-dataset state is not safely
    re-entrant), which means a fresh shuffled order each time — fine for training, where
    the loop only iterates once.
    """
    model_name: str
    layer: int
    hook: str
    data_name: str
    data_subset: str
    sequence_length: int
    seq_batch_size: int                     # sequences per LLM forward
    batch_size: int                         # token count per yielded training batch
    seed: int = 0
    seq_offset_start: int = 0

    def __iter__(self):
        # Stay on GPU through the whole pipeline. ``live_source`` yields GPU tensors,
        # we buffer them on GPU, ``torch.cat`` runs on GPU, and the consumer's
        # ``.to(device, non_blocking=True)`` is a no-op when the tensor is already
        # on-device. Avoids a 32 MB round-trip per LLM batch that previously forced
        # sync points and broke overlap with the streaming dataloader.
        bufs = {k: [] for k in COLUMNS}
        n = 0
        source = live_source(
            model_name=self.model_name,
            layer=self.layer,
            hook=self.hook,
            data_name=self.data_name,
            data_subset=self.data_subset,
            sequence_length=self.sequence_length,
            seq_batch_size=self.seq_batch_size,
            seed=self.seed,
            seq_offset_start=self.seq_offset_start,
        )
        for acts, seq_idx, pos, _ in source:                                # input_ids dropped at training time
            for k, t in zip(COLUMNS, (acts, seq_idx, pos)):
                bufs[k].append(t)
            n += acts.shape[0]
            while n >= self.batch_size:
                cat = {k: torch.cat(v, dim=0) for k, v in bufs.items()}
                yield tuple(cat[k][:self.batch_size] for k in COLUMNS)
                bufs = {k: [v[self.batch_size:]] for k, v in cat.items()}
                n -= self.batch_size


@dataclass
class CacheWriter:
    """Streams ``(acts, seq_idx, pos)`` from a source into shuffled shards on disk.

    Append mode (existing manifest at ``path``): reads the prior manifest, picks up
    ``idx`` from the existing shard count, uses a distinct RNG (``seed + idx``) so the
    new shards' shuffle realisation is independent of the old, and rewrites
    ``manifest.json`` LAST. A crash mid-extract leaves the prior manifest intact and
    the existing data still loadable.
    """
    path: pathlib.Path
    meta: dict = field(default_factory=dict)
    buffer_size: int = 524288                                               # ~1 GB at d_model=1024 bf16
    flush_size: int = 262144                                                # 50% turnover per flush
    seed: int = 0

    def __post_init__(self):
        self.path = pathlib.Path(self.path)
        assert self.flush_size <= self.buffer_size

    def write(self, source, *, steps: int, sequences: list[torch.Tensor] | None = None) -> None:
        """Append ``steps`` more steps to an existing cache, or start fresh.

        ``source`` yields ``(acts, seq_idx, pos)`` per step (the per-LLM-batch granularity
        from :func:`live_source`, with ``input_ids`` already stripped or collected
        externally by the caller). ``sequences`` is the parallel list of ``input_ids``
        tensors that the caller maintains alongside ``source`` for provenance.
        """
        manifest_path = self.path / "manifest.json"
        seq_path = self.path / "sequences.safetensors"
        if manifest_path.exists():
            existing = json.loads(manifest_path.read_text())
            idx = len(list(self.path.glob("shard_*.safetensors")))
            prev_tokens = existing["total_tokens"]
            prev_steps = existing["total_steps"]
            prev_mu_sum = torch.tensor(existing["mu"], dtype=torch.float64) * prev_tokens
            prev_sequences = None
            if seq_path.exists():
                with safe_open(seq_path, framework="pt") as f:
                    prev_sequences = f.get_tensor("sequences")
        else:
            self.path.mkdir(parents=True, exist_ok=True)
            idx, prev_tokens, prev_steps = 0, 0, 0
            prev_mu_sum = 0.0
            prev_sequences = None
        rng = torch.Generator().manual_seed(self.seed + idx)                # distinct RNG per extension

        bufs = {k: [] for k in COLUMNS}
        mu_sum, mu_count = 0.0, 0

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

        for tensors in tqdm(itertools.islice(source, steps), total=steps, desc="caching activations"):
            for k, t in zip(COLUMNS, tensors):
                bufs[k].append(t.cpu())
            mu_sum += bufs["acts"][-1].float().sum(0)
            mu_count += bufs["acts"][-1].shape[0]

            while buffered_size() >= self.buffer_size:
                flush(self.flush_size)

        if buffered_size() > 0:
            flush(buffered_size())

        if sequences is not None:
            new_seq = torch.cat(sequences, dim=0)
            full_seq = torch.cat([prev_sequences, new_seq], dim=0) if prev_sequences is not None else new_seq
            save_file({"sequences": full_seq}, self.path / "sequences.safetensors")

        total_tokens = prev_tokens + mu_count
        manifest_path.write_text(json.dumps(
            {**self.meta, "buffer_size": self.buffer_size, "flush_size": self.flush_size,
             "seed": self.seed, "total_steps": prev_steps + steps, "total_tokens": int(total_tokens),
             "mu": ((prev_mu_sum + mu_sum) / total_tokens).tolist()}, indent=2))
