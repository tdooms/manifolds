"""Train an autoencoder on either a pre-extracted disk cache or a live activation stream.

    uv run train                                                # live mode (Activations); no cache used
    uv run train activations=_activations/qwen3.5-0.8b-l18-mlp  # disk-cache mode (validated)
    uv run train --multirun autoencoder.hoyer=0.0,0.1,0.5       # Hydra sweep

When ``cfg.activations`` is ``null`` (default), training streams activations from the base
model on-the-fly — useful for layer sweeps where caching every layer to disk is wasteful.
When set, it must point at a directory built by ``uv run extract``; the manifest is
validated against ``model_name``, ``layer``, ``hook``, ``data.name``, ``data.subset``,
``data.sequence_length`` and any mismatch crashes immediately. There is no fall-through.

Saves to ``_weights/<model_short>-l<NN>-<hook>/<ae.name>/`` (e.g.
``_weights/qwen3.5-0.8b-l18-mlp/composite-x16-b8-h3e-1/``). A sibling ``source.json``
records the LM provenance (``model_name``, ``layer``, ``hook``) so the dashboard can find
the matching activation cache.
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
from torch.optim import Muon
from tqdm import tqdm
from transformers import AutoConfig

from autoencoders import WEIGHTS, Autoencoder
from autoencoders.utils import Activations, Sparsifier

_HF_REPO_FMT = os.environ.get("BAE_HF_REPO_FMT", "{base}-scope")


@hydra.main(config_path="conf", config_name="train", version_base=None)
def main(cfg: DictConfig) -> None:
    opt_einsum.strategy = "auto-hq"
    torch.manual_seed(cfg.seed)                                             # AE init + any torch-side randomness

    short = cfg.model_name.lower().split("/")[-1]
    save_base = f"{short}-l{cfg.layer:02d}-{cfg.hook}"
    target_tokens = cfg.data.batch_size * cfg.data.sequence_length

    cache = Activations(
        path=pathlib.Path(cfg.activations) if cfg.activations else None,
        model_name=cfg.model_name, layer=cfg.layer, hook=cfg.hook,
        dataset=cfg.data.name, subset=cfg.data.subset,
        seq_len=cfg.data.sequence_length, batch_size=cfg.data.batch_size,
        seed=cfg.seed,
    )
    if cfg.activations is None:
        # Live mode: streaming dataset is unbounded, so no total_tokens assert. d_model/dtype
        # come from the model config (cheap — avoids loading the full LLM just to peek).
        d_model = AutoConfig.from_pretrained(cfg.model_name).get_text_config().hidden_size
        dtype = torch.bfloat16
    else:
        needed = cfg.steps * target_tokens
        assert cache.total_tokens >= needed, (
            f"cache at {cache.path} has {cache.total_tokens:,} tokens, need {needed:,} "
            f"(steps={cfg.steps} × batch={cfg.data.batch_size} × seq={cfg.data.sequence_length}). "
            f"Re-extract with more steps."
        )
        peek_acts, *_ = next(iter(cache))                                   # validates manifest + reads dtype
        d_model = peek_acts.shape[-1]
        dtype = peek_acts.dtype

    autoencoder = Autoencoder.from_config(
        d_model=d_model,
        **OmegaConf.to_container(cfg.autoencoder, resolve=True),
    ).cuda().type(dtype)

    save_dir = WEIGHTS / save_base / autoencoder.name
    assert not (save_dir / "model.safetensors").exists(), (
        f"weights already exist at {save_dir}/model.safetensors. Refusing to overwrite — "
        f"delete the directory or change `autoencoder.tags=` to differentiate this run."
    )

    # Muon for 2-D weights, AdamW for 1-D scalars (e.g. Composite's per-latent Hoyer offset).
    params = list(autoencoder.parameters())
    weights = [p for p in params if p.dim() == 2]
    scalars = [p for p in params if p.dim() != 2]
    optimizers = [Muon(weights, lr=cfg.muon_lr, weight_decay=0)]
    if scalars:
        optimizers.append(torch.optim.AdamW(scalars, lr=cfg.muon_lr, weight_decay=0))

    sparsifier = Sparsifier(autoencoder, nnz=cfg.sparsifier.nnz, total_steps=cfg.steps,
                            warmup=cfg.sparsifier.warmup, finetune=cfg.sparsifier.finetune)

    run_name = f"{save_base}-{autoencoder.name}"
    run = (wandb.init(project=cfg.project, name=run_name, dir="_logs",
                      config=OmegaConf.to_container(cfg, resolve=True))
           if cfg.project else None)

    progress = tqdm(zip(range(cfg.steps), cache), total=cfg.steps)
    device = next(autoencoder.parameters()).device
    scale = torch.zeros((), device=device)                                  # 0-dim; reused so torch.compile won't re-spec

    for step, (acts, *_) in progress:                                       # provenance ignored at train time
        acts = acts.to(device, non_blocking=True)
        scale.fill_(min(1.0, step / max(1, cfg.warmup_steps)))              # warmup_steps=0 → scale=1 immediately
        loss, metrics = autoencoder.loss_fn(acts, scale)
        assert torch.isfinite(loss), f"step {step}: non-finite loss = {loss.item()}"

        for opt in optimizers:
            opt.zero_grad()
        loss.backward()

        progress.set_description(
            f"loss = {loss:.5f} | mse = {metrics['mse']:.5f} | nnz = {sparsifier.nnz:.3f}"
        )
        if run:
            run.log({f"train/{k}": v for k, v in metrics.items()} | {
                "train/loss":          loss.item(),
                "train/scale":         scale.item(),
                "train/learning_rate": optimizers[0].param_groups[0]["lr"],
                "train/nnz":           sparsifier.nnz,
                "train/grad_norm":     torch.nn.utils.get_total_norm([p.grad for p in params]).item(),
                "train/weight_norm":   torch.nn.utils.get_total_norm([p.data for p in params]).item(),
            }, step=step, commit=True)

        for opt in optimizers:
            opt.step()
        sparsifier.step()

    sparsifier.freeze()
    saved = autoencoder.save(save_dir)
    (saved / "source.json").write_text(json.dumps(
        {"model_name": cfg.model_name, "layer": cfg.layer, "hook": cfg.hook}, indent=2))
    if cfg.push_to_hub:
        autoencoder.push(saved, repo=_HF_REPO_FMT.format(base=save_base))
    if cfg.promote:                                                         # immutable privileged copy
        dst = WEIGHTS / save_base / "production" / autoencoder.name
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(saved, dst)

    if run:
        artifact = wandb.Artifact(autoencoder.name, type="autoencoder",
                                  metadata=vars(autoencoder.config) | {
                                      "model_name": cfg.model_name, "layer": cfg.layer, "hook": cfg.hook})
        artifact.add_dir(str(saved))
        run.log_artifact(artifact)
        run.finish()


if __name__ == "__main__":
    main()
