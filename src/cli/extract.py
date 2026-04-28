"""Populate the activation cache from the base model.

    uv run extract                           # uses defaults from train.yaml
    uv run extract steps=4096                # extract more

Output: ``ACTIVATIONS / <base>-l<NN>-<target>/{manifest.json, shard_NNNN.safetensors}``.
The path is derived from ``cfg.model_name`` + ``cfg.hook_layer`` + ``cfg.hook_target``;
no ``activations=`` override.
"""
import hydra
import torch
from datasets import load_dataset
from omegaconf import DictConfig
from torch.backends import opt_einsum
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

from autoencoders import ACTIVATIONS
from autoencoders.utils import CacheWriter, Hooked, hook_module


@hydra.main(config_path="conf", config_name="train", version_base=None)
def main(cfg: DictConfig) -> None:
    opt_einsum.strategy = "auto-hq"

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    model = AutoModelForCausalLM.from_pretrained(cfg.model_name, dtype="auto", device_map="auto")
    model = torch.compile(model)
    hooked = Hooked(model, hook_module(model, cfg.hook_layer, cfg.hook_target))

    dataset = load_dataset(cfg.data.name, name=cfg.data.subset, split="train", streaming=True)
    dataset = dataset.map(
        lambda b: tokenizer(b["text"], truncation=True, padding="max_length", max_length=cfg.data.sequence_length),
        batched=True,
    ).select_columns(["input_ids", "attention_mask"]).with_format("torch")
    loader = DataLoader(dataset, batch_size=cfg.data.batch_size, num_workers=4, prefetch_factor=4, pin_memory=True)

    @torch.no_grad()
    def source():
        for batch in loader:
            batch = {k: v.to(hooked.device, non_blocking=True) for k, v in batch.items()}
            yield hooked(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]), batch

    base = cfg.model_name.lower().split("/")[-1]
    CacheWriter(
        ACTIVATIONS / f"{base}-l{cfg.hook_layer:02d}-{cfg.hook_target}",
        meta={
            "model_name": cfg.model_name,
            "hook_layer": cfg.hook_layer,
            "hook_target": cfg.hook_target,
            "dataset_name": cfg.data.name,
            "dataset_subset": cfg.data.subset,
            "sequence_length": cfg.data.sequence_length,
            "batch_size": cfg.data.batch_size,
        },
    ).write(source(), steps=cfg.steps)


if __name__ == "__main__":
    main()
