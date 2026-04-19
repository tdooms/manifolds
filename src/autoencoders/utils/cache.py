import json
import pathlib
from dataclasses import dataclass

import pandas as pd
import torch
from safetensors.torch import load_file, save_file
from tqdm import tqdm

from autoencoders.utils.samplers import BatchSampler


def write_provenance(path: pathlib.Path, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> None:
    """Long-format provenance table from `[N, B, T]` input_ids and attention_mask.

    One row per activation vector: `(step, batch_idx, position, token_id, attention_mask)`.
    """
    n, b, t = input_ids.shape
    step = torch.arange(n).view(n, 1, 1).expand(n, b, t).reshape(-1)
    batch_idx = torch.arange(b).view(1, b, 1).expand(n, b, t).reshape(-1)
    position = torch.arange(t).view(1, 1, t).expand(n, b, t).reshape(-1)
    pd.DataFrame(
        {
            "step": step.to(torch.int32).numpy(),
            "batch_idx": batch_idx.to(torch.int32).numpy(),
            "position": position.to(torch.int32).numpy(),
            "token_id": input_ids.reshape(-1).to(torch.int32).numpy(),
            "attention_mask": attention_mask.reshape(-1).to(torch.int8).numpy(),
        }
    ).to_feather(path)


@dataclass
class CachedSampler:
    base: BatchSampler
    path: pathlib.Path
    meta: dict
    steps: int
    shard_size: int = 128
    device: str = "cuda"

    def _manifest_path(self) -> pathlib.Path:
        return self.path / "manifest.json"

    def _shard_path(self, idx: int) -> pathlib.Path:
        return self.path / f"shard_{idx:04d}.safetensors"

    def _validate(self, manifest: dict) -> None:
        for k, v in self.meta.items():
            if manifest.get(k) != v:
                raise RuntimeError(
                    f"activation cache at {self.path} mismatches config on '{k}': "
                    f"cache={manifest.get(k)!r} vs cfg={v!r}"
                )
        if manifest["total_steps"] < self.steps:
            raise RuntimeError(
                f"activation cache at {self.path} has {manifest['total_steps']} steps, need {self.steps}"
            )

    def _flush(self, idx: int, acts: list[torch.Tensor], masks: list[torch.Tensor]) -> None:
        tensors = {
            "acts": torch.stack(acts, dim=0).contiguous().cpu(),
            "attention_mask": torch.stack(masks, dim=0).contiguous().cpu(),
        }
        tmp = self._shard_path(idx).with_suffix(".safetensors.tmp")
        save_file(tensors, tmp)
        tmp.rename(self._shard_path(idx))

    def build(self) -> None:
        mp = self._manifest_path()
        if mp.exists():
            manifest = json.loads(mp.read_text())
            if manifest.get("complete"):
                self._validate(manifest)
                return

        self.path.mkdir(parents=True, exist_ok=True)
        buf_acts: list[torch.Tensor] = []
        buf_masks: list[torch.Tensor] = []
        all_ids: list[torch.Tensor] = []
        all_masks: list[torch.Tensor] = []
        shard_idx = 0

        base_iter = iter(self.base)
        for _ in tqdm(range(self.steps), desc="caching activations"):
            acts, batch = next(base_iter)
            ids_cpu = batch["input_ids"].detach().cpu()
            mask_cpu = batch["attention_mask"].detach().cpu()
            buf_acts.append(acts.detach().cpu())
            buf_masks.append(mask_cpu)
            all_ids.append(ids_cpu)
            all_masks.append(mask_cpu)
            if len(buf_acts) == self.shard_size:
                self._flush(shard_idx, buf_acts, buf_masks)
                buf_acts, buf_masks = [], []
                shard_idx += 1

        if buf_acts:
            self._flush(shard_idx, buf_acts, buf_masks)

        write_provenance(
            self.path / "provenance.feather",
            torch.stack(all_ids, dim=0),
            torch.stack(all_masks, dim=0),
        )
        self._manifest_path().write_text(
            json.dumps(
                {**self.meta, "shard_size": self.shard_size, "total_steps": self.steps, "complete": True},
                indent=2,
            )
        )

    def __iter__(self):
        mp = self._manifest_path()
        if not mp.exists():
            raise RuntimeError(f"no activation cache at {self.path}; run `uv run extract` first")
        manifest = json.loads(mp.read_text())
        if not manifest.get("complete"):
            raise RuntimeError(f"activation cache at {self.path} is incomplete; re-run extract")
        self._validate(manifest)

        n_shards = (manifest["total_steps"] + manifest["shard_size"] - 1) // manifest["shard_size"]
        for i in range(n_shards):
            shard = load_file(self._shard_path(i))
            for a, m in zip(shard["acts"].unbind(0), shard["attention_mask"].unbind(0)):
                yield a.to(self.device), {"attention_mask": m.to(self.device)}
