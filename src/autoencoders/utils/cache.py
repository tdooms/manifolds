"""Activation cache. Each shard bundles ``shard_size`` steps of acts/input_ids/attention_mask.

Build once: ``CachedSampler(base=..., path=..., steps=N, meta={...}).build()``.
Read for analysis: ``CachedSampler.open(path, layer=..., hook_target=...)`` — asserts the
cache's hook config matches the requested values, the one footgun worth guarding.

The iterator zeroes ``attention_mask[:, 0]`` before yielding (attention-sink token at pos 0
is excluded from every downstream reduction). ``mu`` is the centroid over the same masked
set, accumulated at build time and exposed via the ``.mu`` property for AE initialisation.
"""
import json
import pathlib
from dataclasses import dataclass
from typing import Any

import torch
from safetensors.torch import load_file, save_file
from tqdm import tqdm


@dataclass
class CachedSampler:
    path: pathlib.Path
    base: Any = None
    meta: dict | None = None
    steps: int = 0
    shard_size: int = 128
    device: str = "cuda"

    @property
    def mu(self) -> torch.Tensor:
        return torch.tensor(json.loads((self.path / "manifest.json").read_text())["mu"])

    @classmethod
    def open(cls, path, layer: int, hook_target: str, device: str = "cuda") -> "CachedSampler":
        path = pathlib.Path(path)
        manifest = json.loads((path / "manifest.json").read_text())
        if (manifest["hook_layer"], manifest["hook_target"]) != (layer, hook_target):
            raise RuntimeError(
                f"cache at {path} hook mismatch: "
                f"cache=(layer={manifest['hook_layer']!r}, target={manifest['hook_target']!r}) "
                f"vs requested=(layer={layer!r}, target={hook_target!r})"
            )
        return cls(path=path, device=device)

    def build(self) -> None:
        if (self.path / "manifest.json").exists(): return
        self.path.mkdir(parents=True, exist_ok=True)

        buf, idx = [], 0
        mu_sum, mu_count = None, 0
        for _, (acts, batch) in tqdm(zip(range(self.steps), self.base), total=self.steps, desc="caching activations"):
            sample = {"acts": acts.cpu(), "input_ids": batch["input_ids"].cpu(), "attention_mask": batch["attention_mask"].cpu()}

            valid = sample["attention_mask"].bool()
            valid[:, 0] = False                                              # drop attention sink at pos 0
            x = sample["acts"][valid].float()
            mu_sum = x.sum(0) if mu_sum is None else mu_sum + x.sum(0)
            mu_count += x.shape[0]

            buf.append(sample)
            if len(buf) == self.shard_size:
                self._flush(idx, buf); buf, idx = [], idx + 1
        if buf:
            self._flush(idx, buf)

        (self.path / "manifest.json").write_text(json.dumps(
            {**self.meta, "shard_size": self.shard_size, "total_steps": self.steps,
             "mu": (mu_sum / mu_count).tolist()}, indent=2))

    def _flush(self, idx: int, buf: list[dict]) -> None:
        save_file({k: torch.stack([s[k] for s in buf]) for k in buf[0]},
                  self.path / f"shard_{idx:04d}.safetensors")

    def __iter__(self):
        (self.path / "manifest.json").read_text()                          # crash loudly if cache is missing
        for shard_path in sorted(self.path.glob("shard_*.safetensors")):
            shard = load_file(shard_path)
            for acts, ids, mask in zip(shard["acts"].unbind(0), shard["input_ids"].unbind(0), shard["attention_mask"].unbind(0)):
                mask = mask.clone()
                mask[:, 0] = 0                                              # attention-sink: pos 0 excluded from every consumer
                yield acts.to(self.device), {"input_ids": ids.to(self.device), "attention_mask": mask.to(self.device)}
