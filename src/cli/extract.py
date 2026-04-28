"""Populate the activation cache from the base model.

    uv run extract                           # uses defaults from train.yaml
    uv run extract steps=8192                # extract more

Output: ``ACTIVATIONS / <base>-l<NN>-<target>/{manifest.json, shard_NNNN.safetensors,
sequences.safetensors}``. The path is derived from ``cfg.model_name`` + ``cfg.hook_layer``
+ ``cfg.hook_target``.

Per-shard storage is token-flat (BOS + padding dropped at write time). ``sequences`` is the
full ``(n_seqs, sequence_length)`` source-token table; combined with ``(seq_idx, pos)`` per
cached token, every activation can be retraced to its exact source row + column.
"""
import hydra
import torch
from datasets import load_dataset
from omegaconf import DictConfig
from safetensors.torch import save_file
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
    dataset = dataset.shuffle(seed=cfg.seed, buffer_size=10_000)
    dataset = dataset.map(
        lambda b: tokenizer(b["text"], truncation=True, padding="max_length", max_length=cfg.data.sequence_length),
        batched=True,
    ).select_columns(["input_ids", "attention_mask"]).with_format("torch")
    loader = DataLoader(dataset, batch_size=cfg.data.batch_size, num_workers=4, prefetch_factor=4, pin_memory=True)

    base = cfg.model_name.lower().split("/")[-1]
    out = ACTIVATIONS / f"{base}-l{cfg.hook_layer:02d}-{cfg.hook_target}"
    sequences: list[torch.Tensor] = []
    seq_offset = 0

    @torch.no_grad()
    def source():
        nonlocal seq_offset
        for batch in loader:
            batch = {k: v.to(hooked.device, non_blocking=True) for k, v in batch.items()}
            acts = hooked(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
            mask = batch["attention_mask"].bool()
            mask[:, 0] = False                                              # drop BOS / attention sink
            b, t = batch["input_ids"].shape
            sequences.append(batch["input_ids"].cpu().int())
            seq_idx = (torch.arange(b, device=hooked.device) + seq_offset)[:, None].expand(b, t)
            pos = torch.arange(t, device=hooked.device)[None, :].expand(b, t)
            seq_offset += b
            yield acts[mask], seq_idx[mask], pos[mask]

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
    ).write(source(), steps=cfg.steps)

    save_file({"sequences": torch.cat(sequences, dim=0)}, out / "sequences.safetensors")


if __name__ == "__main__":
    main()
