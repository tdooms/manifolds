"""Train an autoencoder on a pre-extracted activation cache.

Examples:

    uv run train activations=data/activations/qwen3.5-0.8b-l18-mlp
    uv run train --multirun autoencoder.alpha=0.0,0.1,0.5

The cache manifest is checked against the requested model/layer/hook/data
settings before training starts.
"""

import json
import os
import pathlib
import shutil

import hydra
import torch
import wandb
from omegaconf import DictConfig, OmegaConf
from torch.backends import opt_einsum

from bae import WEIGHTS, Activations, Autoencoder, Sparsifier

_HF_REPO_FMT = os.environ.get("BAE_HF_REPO_FMT")


@hydra.main(config_path="conf", config_name="train", version_base=None)
def main(cfg: DictConfig) -> None:
    if cfg.push_to_hub and not _HF_REPO_FMT:
        raise RuntimeError("set BAE_HF_REPO_FMT='<org>/{base}-...' before push_to_hub=true")
    opt_einsum.strategy = "auto-hq"
    torch.manual_seed(cfg.seed)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True

    save_base = f"{cfg.model_name.lower().split('/')[-1]}-l{cfg.layer:02d}-{cfg.hook}"
    cache = Activations(
        path=pathlib.Path(cfg.activations),
        model_name=cfg.model_name, layer=cfg.layer, hook=cfg.hook,
        dataset=cfg.data.name, subset=cfg.data.subset,
        seq_len=cfg.data.sequence_length, batch_size=cfg.data.batch_size,
    )
    needed = int(cfg.steps) * int(cfg.data.batch_size) * int(cfg.data.sequence_length)
    if cache.total_tokens < needed:
        raise RuntimeError(
            f"cache at {cache.path} has {cache.total_tokens:,} tokens, need {needed:,}. "
            "Re-extract with more steps."
        )
    peek_acts, *_ = next(iter(cache))
    d_model, dtype = peek_acts.shape[-1], peek_acts.dtype

    autoencoder = Autoencoder.from_config(
        d_model=d_model,
        **OmegaConf.to_container(cfg.autoencoder, resolve=True),
    ).cuda().type(dtype)

    save_dir = WEIGHTS / save_base / autoencoder.name
    if (save_dir / "model.safetensors").exists():
        raise FileExistsError(
            f"weights already exist at {save_dir}/model.safetensors. "
            "Delete the directory or change `autoencoder.tags=` to differentiate this run."
        )

    from tensor_optimizers import AuroraLR  # ty: ignore[unresolved-import]
    # AuroraLR in the (L+R, L-R) eigen-chart of the bilinear pair; Muon on the big C
    # (5 NS steps vs Aurora's 24 — C is ~97% of the optimiser cost).
    optimizers = [
        AuroraLR(autoencoder.left.weight, autoencoder.right.weight, lr=cfg.lr, weight_decay=cfg.wd),
        torch.optim.Muon([autoencoder.composition.weight], lr=cfg.lr, weight_decay=cfg.wd),
    ]
    sparsifier = Sparsifier(autoencoder.sparsify, total_steps=cfg.steps, **cfg.sparsifier)

    run = None
    if cfg.project:
        run = wandb.init(
            project=cfg.project,
            name=f"{save_base}-{autoencoder.name}",
            dir="data/logs",
            config=OmegaConf.to_container(cfg, resolve=True),
        )

    autoencoder.fit(cache, optimizers, sparsifier, cfg.steps, wandb_run=run)

    saved = autoencoder.save(save_dir)
    source = {"model_name": cfg.model_name, "layer": cfg.layer, "hook": cfg.hook}
    (saved / "source.json").write_text(json.dumps(source, indent=2))

    if cfg.push_to_hub:
        from huggingface_hub import HfApi  # lazy: only loaded on push
        HfApi().upload_folder(folder_path=saved, repo_id=_HF_REPO_FMT.format(base=save_base))
    if cfg.promote:
        dst = WEIGHTS / save_base / "production" / autoencoder.name
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(saved, dst)
    if run is not None:
        artifact = wandb.Artifact(
            autoencoder.name, type="autoencoder",
            metadata=vars(autoencoder.config) | source,
        )
        artifact.add_dir(str(saved))
        run.log_artifact(artifact)
        run.finish()


if __name__ == "__main__":
    main()
