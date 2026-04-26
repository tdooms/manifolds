"""Hydra-driven training entry point.

    uv run train                                                # defaults
    uv run train autoencoder.kind=mixed sparsifier.nnz=0.1
    uv run train --multirun autoencoder.hoyer=0.0,0.1,0.5
"""
import pathlib

import hydra
import torch
import wandb
from datasets import load_dataset
from omegaconf import DictConfig, OmegaConf
from torch.backends import opt_einsum
from torch.optim import Muon
from torch.optim.lr_scheduler import LinearLR
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from autoencoders import Autoencoder
from autoencoders.utils import BatchSampler, CachedSampler, Hooked, Sparsifier, hook_module, topk_mask


@hydra.main(config_path="conf", config_name="train", version_base=None)
def main(cfg: DictConfig) -> None:
    opt_einsum.strategy = "auto-hq"

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    model = AutoModelForCausalLM.from_pretrained(cfg.model_name, dtype="auto", device_map="auto")
    model = torch.compile(model)

    dataset = load_dataset(cfg.data.name, name=cfg.data.subset, split="train", streaming=True).with_format("torch")
    dataset = dataset.map(lambda b: tokenizer(b["text"], truncation=True, padding=True, max_length=cfg.data.sequence_length), batched=True)

    autoencoder = Autoencoder.from_config(
        d_model=model.config.hidden_size,
        layer=cfg.hook_layer,
        hook_target=cfg.hook_target,
        **OmegaConf.to_container(cfg.autoencoder, resolve=True),
    ).cuda().type(model.dtype)

    # All v2 params are 2D (weights only, no biases), so a single Muon optimiser handles everything.
    muon = Muon(list(autoencoder.parameters()), lr=cfg.muon_lr, weight_decay=0)
    scheduler = LinearLR(muon, start_factor=1.0, end_factor=0.0, total_iters=cfg.steps)

    # Top-k by gauge-invariant effective contribution |D[k, j]| · ‖L_j‖·‖R_j‖, not raw |D|.
    # Avoids keeping phantom features (nonzero D, tiny L/R magnitude → no real contribution).
    def importance_mask_fn(w, k):
        with torch.no_grad():
            s = (autoencoder.left.weight.norm(dim=1) * autoencoder.right.weight.norm(dim=1)).to(w.dtype)
        importance = w.abs() * s[None, :]
        return (importance >= importance.flatten().topk(k).values[-1]).to(w.dtype)

    sparsifier = Sparsifier(
        [autoencoder.down] if hasattr(autoencoder, "down") else [],
        nnz=cfg.sparsifier.nnz,
        total_steps=cfg.steps,
        mask_fn=importance_mask_fn if hasattr(autoencoder, "down") else topk_mask,
        warmup=cfg.sparsifier.warmup,
        finetune=cfg.sparsifier.finetune,
        power=cfg.sparsifier.power,
    )

    hooked = Hooked(model, hook_module(model, cfg.hook_layer, cfg.hook_target))
    sampler = BatchSampler(hooked, dataset, batch_size=cfg.data.batch_size, n_ctx=cfg.data.sequence_length)
    if cfg.activations is not None:
        sampler = CachedSampler(
            base=sampler,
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
        autoencoder.mu.copy_(sampler.mu.to(autoencoder.mu))
    progress = tqdm(zip(range(cfg.steps), sampler), total=cfg.steps)

    base = cfg.model_name.lower().split('/')[-1]
    name = f"{base}-{autoencoder.config.name}"
    run = wandb.init(project=cfg.project, name=name, dir="_logs", config=OmegaConf.to_container(cfg, resolve=True)) if cfg.project else None

    for step, (acts, batch) in progress:
        scale = torch.tensor(min(1.0, step / cfg.warmup_steps))
        loss, metrics = autoencoder.loss_fn(acts, batch['attention_mask'], scale)

        muon.zero_grad()
        loss.backward()

        params = list(autoencoder.parameters())
        metrics['train/scale'] = scale.item()
        metrics['train/loss'] = loss.item()
        metrics['train/learning_rate'] = scheduler.get_last_lr()[0]
        metrics['train/grad_norm'] = torch.nn.utils.get_total_norm([p.grad for p in params if p.grad is not None])
        metrics['train/weight_norm'] = torch.nn.utils.get_total_norm([p.data for p in params])
        metrics['train/nnz'] = sparsifier.nnz

        progress.set_description(f"loss = {loss:.5f} | mse = {metrics['train/mse']:.5f} | hoyer = {metrics['train/hoyer']:.4f} | nnz = {metrics['train/nnz']:.3f}")

        run.log(metrics, step=step, commit=True) if run else None

        muon.step()
        scheduler.step()
        sparsifier.step()

    sparsifier.freeze()
    autoencoder.save(cfg.model_name, push_to_hub=cfg.push_to_hub)

    if run:
        artifact = wandb.Artifact(autoencoder.config.name, type="autoencoder", metadata=vars(autoencoder.config))
        artifact.add_dir(f"_weights/{base}/{autoencoder.config.name}")
        run.log_artifact(artifact)
        run.finish()


if __name__ == "__main__":
    main()
