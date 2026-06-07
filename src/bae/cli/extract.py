"""Populate the activation cache from a causal LM.

    uv run extract                           # fresh extract; refuses to overwrite

Writes ``ACTIVATIONS / <base>-l<NN>-<hook>/{shard_*, sequences, manifest}``. Token-flat:
BOS + padding dropped at write time; ``(seq_idx, pos)`` per token plus the seeded
``sequences`` table give full provenance back to the source corpus.

This file is a thin layer over HF: ``AutoTokenizer`` + ``AutoModelForCausalLM`` +
``datasets.load_dataset`` streamed through a forward hook, written via
:func:`write_shards`. For a different modality, copy this file and swap the loaders —
there is no shared abstraction to learn.
"""
import hydra
import torch
from datasets import load_dataset
from omegaconf import DictConfig
from torch.backends import opt_einsum
from transformers import AutoModelForCausalLM, AutoTokenizer

from bae import ACTIVATIONS
from bae.utils import write_shards


@hydra.main(config_path="conf", config_name="extract", version_base=None)
def main(cfg: DictConfig) -> None:
    torch.set_grad_enabled(False)
    opt_einsum.strategy = "auto-hq"
    short = cfg.model_name.lower().split("/")[-1]
    out = ACTIVATIONS / f"{short}-l{cfg.layer:02d}-{cfg.hook}"
    if (out / "manifest.json").exists():
        raise SystemExit(f"cache already exists at {out}. Delete the directory to start fresh.")

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    model = torch.compile(AutoModelForCausalLM.from_pretrained(
        cfg.model_name, dtype="auto", device_map="auto").eval())
    block = model.model.layers[cfg.layer]                                       # Llama/Qwen/Gemma block path
    target = block.mlp if cfg.hook == "mlp" else block
    captured: dict[str, torch.Tensor] = {}
    target.register_forward_hook(lambda _m, inputs, _o: captured.update(acts=inputs[0]))

    ds = (load_dataset(cfg.data.name, name=cfg.data.subset, split="train", streaming=True)
          .shuffle(seed=cfg.seed, buffer_size=10_000)
          .map(lambda b: tokenizer(b["text"], truncation=True, padding="max_length",
                                   max_length=cfg.data.sequence_length), batched=True)
          .select_columns(["input_ids", "attention_mask"])
          .with_format("torch"))

    def stream():
        seq_offset = 0
        for batch in ds.iter(batch_size=cfg.data.batch_size):
            ids = batch["input_ids"].to(model.device)
            attn = batch["attention_mask"].to(model.device)
            model(input_ids=ids, attention_mask=attn)
            mask = attn.bool()
            mask[:, 0] = False                                                  # drop BOS
            b, t = ids.shape
            seq_idx = (torch.arange(b, device=model.device) + seq_offset)[:, None].expand(b, t)
            pos = torch.arange(t, device=model.device)[None, :].expand(b, t)
            seq_offset += b
            yield captured["acts"][mask], seq_idx[mask], pos[mask], ids         # 4th elt → sequences.safetensors

    meta = {"model_name": cfg.model_name, "layer": cfg.layer, "hook": cfg.hook,
            "dataset_name": cfg.data.name, "dataset_subset": cfg.data.subset,
            "sequence_length": cfg.data.sequence_length}
    write_shards(out, stream(), meta=meta, steps=cfg.steps, seed=cfg.seed)


if __name__ == "__main__":
    main()
