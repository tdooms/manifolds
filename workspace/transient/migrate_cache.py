"""One-shot: backfill input_ids into existing shards from provenance.feather.

The old cache.py wrote shards with only acts+attention_mask; token_ids lived in a
separate provenance.feather. The new cache.py expects input_ids inside the shard.
Rewrites each shard in place, then deletes provenance.feather.

    uv run python workspace/transient/migrate_cache.py _activations/qwen3-0.6b-l18-mlp
"""
import json, pathlib, sys

import polars as pl
import torch
from safetensors.torch import load_file, save_file
from tqdm import tqdm

path = pathlib.Path(sys.argv[1])
manifest = json.loads((path / "manifest.json").read_text())
shard_size, total_steps = manifest["shard_size"], manifest["total_steps"]

token_ids = pl.read_ipc(path / "provenance.feather")["token_id"].to_torch().to(torch.int64)
batch, seq = load_file(path / "shard_0000.safetensors")["acts"].shape[1:3]
ids = token_ids.view(total_steps, batch, seq)

for i in tqdm(range((total_steps + shard_size - 1) // shard_size), desc="migrating shards"):
    shard = load_file(path / f"shard_{i:04d}.safetensors")
    n = shard["acts"].shape[0]
    start = i * shard_size
    save_file({"acts": shard["acts"],
               "input_ids": ids[start:start + n],
               "attention_mask": shard["attention_mask"]},
              path / f"shard_{i:04d}.safetensors")

(path / "provenance.feather").unlink()
print("done")
