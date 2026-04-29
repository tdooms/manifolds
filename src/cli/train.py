"""Train an autoencoder on either a pre-extracted disk cache or a live activation stream.

    uv run train                                                # live mode (LiveCache); no cache used
    uv run train activations=_activations/qwen3.5-0.8b-l18-mlp  # disk-cache mode (Cache, validated)
    uv run train --multirun autoencoder.hoyer=0.0,0.1,0.5       # Hydra sweep

When ``cfg.activations`` is ``null`` (default), training streams activations from the base
model on-the-fly via :class:`LiveCache` — useful for layer sweeps where caching every
layer to disk is wasteful. When set, it must point at a directory built by ``uv run extract``;
the manifest is validated against ``model_name``, ``layer``, ``hook``,
``data.name``, ``data.subset``, ``data.sequence_length`` and any mismatch crashes
immediately. There is no fall-through.

Saves to ``WEIGHTS / <base> / <ae.config.name>``.
"""
import pathlib

import hydra
import torch
import wandb
from omegaconf import DictConfig, OmegaConf
from torch.backends import opt_einsum
from torch.optim import Muon
from torch.optim.lr_scheduler import LinearLR
from tqdm import tqdm
from transformers import AutoConfig

from autoencoders import WEIGHTS, Autoencoder
from autoencoders.utils import Cache, LiveCache, Sparsifier


@hydra.main(config_path="conf", config_name="train", version_base=None)
def main(cfg: DictConfig) -> None:
    opt_einsum.strategy = "auto-hq"
    torch.manual_seed(cfg.seed)                                             # AE init + any torch-side randomness

    base = cfg.model_name.lower().split("/")[-1]
    target_tokens = cfg.data.batch_size * cfg.data.sequence_length

    if cfg.activations is None:
        # Live mode: no disk cache. d_model and dtype come from the model config (cheap;
        # avoids loading the full LLM just to peek). LiveCache will spin up the model on
        # first __iter__ and reuse it; the streaming dataset is unbounded so no
        # total_tokens assert.
        cache = LiveCache(
            model_name=cfg.model_name,
            layer=cfg.layer,
            hook=cfg.hook,
            data_name=cfg.data.name,
            data_subset=cfg.data.subset,
            sequence_length=cfg.data.sequence_length,
            seq_batch_size=cfg.data.batch_size,
            batch_size=target_tokens,
            seed=cfg.seed,
        )
        d_model = AutoConfig.from_pretrained(cfg.model_name).get_text_config().hidden_size
        dtype = torch.bfloat16
    else:
        # Cache mode: validate every relevant manifest field; any mismatch crashes
        # before training starts. The total_tokens assert ensures the loop won't run
        # out of data mid-training.
        cache = Cache(
            pathlib.Path(cfg.activations),
            batch_size=target_tokens,
            model_name=cfg.model_name,
            layer=cfg.layer,
            hook=cfg.hook,
            dataset_name=cfg.data.name,
            dataset_subset=cfg.data.subset,
            sequence_length=cfg.data.sequence_length,
        )
        needed = cfg.steps * target_tokens
        assert cache.total_tokens >= needed, (
            f"cache at {cache.path} has {cache.total_tokens:,} tokens, need {needed:,} "
            f"(steps={cfg.steps} × batch={cfg.data.batch_size} × seq={cfg.data.sequence_length}). "
            f"Run `uv run extract steps=<more> append=true` to extend."
        )
        peek_acts, _, _ = next(iter(cache))                                 # validates manifest + reads dtype
        d_model = peek_acts.shape[-1]
        dtype = peek_acts.dtype

    autoencoder = Autoencoder.from_config(
        d_model=d_model,
        layer=cfg.layer,
        hook=cfg.hook,
        **OmegaConf.to_container(cfg.autoencoder, resolve=True),
    ).cuda().type(dtype)

    # Fail-fast: refuse to overwrite an already-trained checkpoint. This makes a re-run of
    # a partially-completed multirun a no-op for done configs (just delete one to redo).
    save_dir = WEIGHTS / base / autoencoder.config.name
    assert not (save_dir / "model.safetensors").exists(), (
        f"weights already exist at {save_dir}/model.safetensors. Refusing to overwrite — "
        f"delete the directory or change `autoencoder.tags=` to differentiate this run."
    )

    # Muon for 2-D weights, AdamW for 1-D (e.g. Mixed's per-composite Hoyer offset).
    weights = [p for p in autoencoder.parameters() if p.dim() == 2]
    scalars = [p for p in autoencoder.parameters() if p.dim() == 1]
    optimizers = [Muon(weights, lr=cfg.muon_lr, weight_decay=0)]
    if scalars:
        optimizers.append(torch.optim.AdamW(scalars, lr=cfg.muon_lr, weight_decay=0))
    schedulers = [LinearLR(opt, start_factor=1.0, end_factor=0.0, total_iters=cfg.steps) for opt in optimizers]

    # Top-k by gauge-invariant effective contribution: |D[k,j]|·‖L_j‖·‖R_j‖. Avoids phantom
    # features (large D, vanishing L/R) winning the mask.
    def importance(w, k):
        with torch.no_grad():
            s = (autoencoder.left.weight.norm(dim=1) * autoencoder.right.weight.norm(dim=1)).to(w.dtype)
        score = w.abs() * s[None, :]
        return (score >= score.flatten().topk(k).values[-1]).to(w.dtype)

    sparsifier = Sparsifier(
        autoencoder.sparsify,
        nnz=cfg.sparsifier.nnz,
        total_steps=cfg.steps,
        mask_fn=importance,
        warmup=cfg.sparsifier.warmup,
        finetune=cfg.sparsifier.finetune,
    )

    progress = tqdm(zip(range(cfg.steps), cache), total=cfg.steps)
    device = next(autoencoder.parameters()).device

    name = f"{base}-{autoencoder.config.name}"
    run = (wandb.init(project=cfg.project, name=name, dir="_logs",
                      config=OmegaConf.to_container(cfg, resolve=True))
           if cfg.project else None)

    for step, (acts, *_) in progress:                                       # provenance ignored at train time
        acts = acts.to(device, non_blocking=True)
        scale = torch.tensor(min(1.0, step / max(1, cfg.warmup_steps)))     # warmup_steps=0 → scale=1 immediately
        loss, metrics = autoencoder.loss_fn(acts, scale)
        assert torch.isfinite(loss), f"step {step}: non-finite loss = {loss.item()}, metrics = {metrics}"

        for opt in optimizers:
            opt.zero_grad()
        loss.backward()

        params = list(autoencoder.parameters())
        metrics["train/scale"] = scale.item()
        metrics["train/loss"] = loss.item()
        metrics["train/learning_rate"] = schedulers[0].get_last_lr()[0]
        metrics["train/grad_norm"] = torch.nn.utils.get_total_norm([p.grad for p in params if p.grad is not None])
        metrics["train/weight_norm"] = torch.nn.utils.get_total_norm([p.data for p in params])
        metrics.setdefault("train/nnz", sparsifier.nnz)                     # AE-reported nnz wins (e.g. STE-mask)

        progress.set_description(
            f"loss = {loss:.5f} | mse = {metrics['train/mse']:.5f} | nnz = {metrics['train/nnz']:.3f}"
        )

        if run:
            run.log(metrics, step=step, commit=True)

        for opt in optimizers:
            opt.step()
        for sch in schedulers:
            sch.step()
        sparsifier.step()

    sparsifier.freeze()
    autoencoder.save(cfg.model_name, push_to_hub=cfg.push_to_hub)

    if cfg.promote:                                                         # immutable privileged copy
        import shutil
        src = WEIGHTS / base / autoencoder.config.name
        dst = WEIGHTS / base / "production" / autoencoder.config.name
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)

    if run:
        artifact = wandb.Artifact(autoencoder.config.name, type="autoencoder", metadata=vars(autoencoder.config))
        artifact.add_dir(str(WEIGHTS / base / autoencoder.config.name))
        run.log_artifact(artifact)
        run.finish()


if __name__ == "__main__":
    main()
