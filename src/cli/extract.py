"""Populate the activation cache from the base model.

    uv run extract                           # fresh extract; FAILS if cache already exists
    uv run extract steps=8192                # fresh extract with overridden step count
    uv run extract append=true steps=4096    # extend an existing cache by 4096 more steps

Writes ``ACTIVATIONS / <base>-l<NN>-<target>/{shard_*, sequences, manifest}``. Token-flat:
BOS + padding dropped at write time; ``(seq_idx, pos)`` per token plus the seeded
``sequences`` table give full provenance back to the source corpus.

Append mode skips already-consumed samples via ``IterableDataset.skip(prev_steps × prev_batch_size)``
and continues ``seq_offset`` from the existing sequences table — no provenance collisions.

Implementation: the model + tokenizer + dataloader + hook + mask machinery lives in
:func:`autoencoders.utils.live_source`. This script is a thin wrapper that:
1. Refuses to overwrite an existing cache without explicit ``append=true``.
2. Reads the existing manifest in append mode for `seq_offset_start` and `dataset.skip`.
3. Wraps ``live_source`` to collect ``input_ids`` into the sequences table on the side.
4. Hands the resulting ``(acts, seq_idx, pos)`` generator to :class:`CacheWriter`.
"""
import json

import hydra
import torch
from omegaconf import DictConfig
from safetensors import safe_open
from torch.backends import opt_einsum

from autoencoders import ACTIVATIONS
from autoencoders.utils import CacheWriter, live_source


@hydra.main(config_path="conf", config_name="extract", version_base=None)
def main(cfg: DictConfig) -> None:
    opt_einsum.strategy = "auto-hq"

    base = cfg.model_name.lower().split("/")[-1]
    out = ACTIVATIONS / f"{base}-l{cfg.hook_layer:02d}-{cfg.hook_target}"

    if (out / "manifest.json").exists() and not cfg.append:
        raise SystemExit(
            f"cache already exists at {out}. Pass `append=true` to extend it (adds `steps` "
            f"more steps), or delete the directory to start fresh."
        )

    seq_offset_start = 0
    skip_samples = 0
    if cfg.append and (out / "manifest.json").exists():                     # extend an existing cache
        prev = json.loads((out / "manifest.json").read_text())
        with safe_open(out / "sequences.safetensors", framework="pt") as f:
            seq_offset_start = f.get_tensor("sequences").shape[0]           # avoid colliding seq_idx
        skip_samples = prev["total_steps"] * prev["batch_size"]

    sequences: list[torch.Tensor] = []

    def source():
        """Wrap ``live_source`` to collect ``input_ids`` into the ``sequences`` list (provenance
        side-effect) while yielding only ``(acts, seq_idx, pos)`` to the writer."""
        gen = live_source(
            model_name=cfg.model_name,
            layer=cfg.hook_layer,
            hook_target=cfg.hook_target,
            data_name=cfg.data.name,
            data_subset=cfg.data.subset,
            sequence_length=cfg.data.sequence_length,
            seq_batch_size=cfg.data.batch_size,
            seed=cfg.seed,
            seq_offset_start=seq_offset_start,
            skip_samples=skip_samples,
        )
        for acts, seq_idx, pos, input_ids in gen:
            sequences.append(input_ids.cpu().int())
            yield acts, seq_idx, pos

    CacheWriter(
        out,
        meta={
            "model_name": cfg.model_name,
            "hook_layer": cfg.hook_layer,
            "hook_target": cfg.hook_target,
            "dataset_name": cfg.data.name,
            "dataset_subset": cfg.data.subset,
            "sequence_length": cfg.data.sequence_length,
            "batch_size": cfg.data.batch_size,
        },
        seed=cfg.seed,
    ).write(source(), steps=cfg.steps, sequences=sequences)


if __name__ == "__main__":
    main()
