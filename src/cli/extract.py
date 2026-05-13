"""Populate the activation cache from the base model.

    uv run extract                           # fresh extract; FAILS if cache already exists

Writes ``ACTIVATIONS / <base>-l<NN>-<hook>/{shard_*, sequences, manifest}``. Token-flat:
BOS + padding dropped at write time; ``(seq_idx, pos)`` per token plus the seeded
``sequences`` table give full provenance back to the source corpus.
"""
import hydra
import torch
from omegaconf import DictConfig
from torch.backends import opt_einsum

from autoencoders import ACTIVATIONS
from autoencoders.utils import Activations


@hydra.main(config_path="conf", config_name="extract", version_base=None)
@torch.no_grad()
def main(cfg: DictConfig) -> None:
    opt_einsum.strategy = "auto-hq"
    short = cfg.model_name.lower().split("/")[-1]
    out = ACTIVATIONS / f"{short}-l{cfg.layer:02d}-{cfg.hook}"
    if (out / "manifest.json").exists():
        raise SystemExit(f"cache already exists at {out}. Delete the directory to start fresh.")
    Activations(model_name=cfg.model_name, layer=cfg.layer, hook=cfg.hook,
                dataset=cfg.data.name, subset=cfg.data.subset,
                seq_len=cfg.data.sequence_length, batch_size=cfg.data.batch_size,
                seed=cfg.seed).write(out, steps=cfg.steps)


if __name__ == "__main__":
    main()
