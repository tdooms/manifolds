"""Populate the activation cache from the base model.

Distinct from training: this entry point only runs the base model's forward pass
to extract and cache hook-point activations. No autoencoder is built or trained.

    uv run extract activations=_activations/qwen3-0.6b-l18-mlp steps=2048
"""

import pathlib

import hydra
import torch
from datasets import load_dataset
from omegaconf import DictConfig
from torch.backends import opt_einsum
from transformers import AutoModelForCausalLM, AutoTokenizer

from autoencoders.utils import BatchSampler, CachedSampler, Hooked, Input


def _hook_module(model, layer: int, target: str):
    block = model.model.layers[layer]
    return {"layer": block, "mlp": block.mlp}[target]


@hydra.main(config_path="conf", config_name="train", version_base=None)
def main(cfg: DictConfig) -> None:
    if cfg.activations is None:
        raise RuntimeError("extract requires `activations=<path>` to specify the cache location")

    opt_einsum.strategy = "auto-hq"

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    model = AutoModelForCausalLM.from_pretrained(cfg.model_name, dtype="auto", device_map="auto")
    model = torch.compile(model)

    dataset = load_dataset(cfg.data.name, name=cfg.data.subset, split="train", streaming=True).with_format("torch")
    dataset = dataset.map(
        lambda b: tokenizer(b["text"], truncation=True, padding=True, max_length=cfg.data.sequence_length),
        batched=True,
    )

    hooked = Hooked(model, module=Input(_hook_module(model, cfg.hook_layer, cfg.hook_target)))
    base = BatchSampler(hooked, dataset, batch_size=cfg.data.batch_size, n_ctx=cfg.data.sequence_length)

    sampler = CachedSampler(
        base=base,
        path=pathlib.Path(cfg.activations),
        steps=cfg.steps,
        meta={
            "model_name": cfg.model_name,
            "hook_layer": cfg.hook_layer,
            "hook_target": cfg.hook_target,
            "dataset_name": cfg.data.name,
            "dataset_subset": cfg.data.subset,
            "sequence_length": cfg.data.sequence_length,
            "batch_size": cfg.data.batch_size,
            "dtype": str(model.dtype),
        },
    )
    sampler.build()


if __name__ == "__main__":
    main()
