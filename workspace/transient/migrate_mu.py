"""One-shot: backfill μ (centroid over unmasked, pos≥1 tokens) into manifest.json.

    uv run python workspace/transient/migrate_mu.py _activations/qwen3-0.6b-l18-mlp
"""
import json, pathlib, sys

import torch
from safetensors.torch import load_file
from tqdm import tqdm

path = pathlib.Path(sys.argv[1])
manifest = json.loads((path / "manifest.json").read_text())

mu_sum, mu_count = None, 0
for shard_path in tqdm(sorted(path.glob("shard_*.safetensors")), desc="computing μ"):
    shard = load_file(shard_path)
    valid = shard["attention_mask"].bool()
    valid[..., 0] = False                                                   # drop attention sink at pos 0
    x = shard["acts"][valid].float()
    mu_sum = x.sum(0) if mu_sum is None else mu_sum + x.sum(0)
    mu_count += x.shape[0]

mu = mu_sum / mu_count
manifest["mu"] = mu.tolist()
(path / "manifest.json").write_text(json.dumps(manifest, indent=2))
print(f"‖μ‖ = {mu.norm().item():.3f}, n = {mu_count:,}")
