from dataclasses import dataclass

import torch


@dataclass
class BatchSampler:
    model: object
    dataset: object
    batch_size: int = 32
    n_ctx: int = 256
    device: str = "cuda"
    keys: tuple = ("input_ids", "attention_mask")

    @torch.no_grad()
    def __iter__(self):
        for batch in self.dataset.iter(batch_size=self.batch_size):
            batch = {k: v.to(self.device)[..., :self.n_ctx] for k, v in batch.items() if k in self.keys}
            yield self.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]), batch
