"""Train an autoencoder on a pre-extracted activation cache.

    uv run train                                                # all defaults
    uv run train autoencoder.kind=mixed sparsifier.nnz=0.1
    uv run train --multirun autoencoder.hoyer=0.0,0.1,0.5

Reads ``ACTIVATIONS / <base>-l<NN>-<target>/`` (built by ``uv run extract``).
Writes ``WEIGHTS / <base> / <ae.config.name>/``.
"""
import hydra
import torch
import wandb
from omegaconf import DictConfig, OmegaConf
from torch.backends import opt_einsum
from torch.optim import Muon
from torch.optim.lr_scheduler import LinearLR
from tqdm import tqdm

from autoencoders import ACTIVATIONS, WEIGHTS, Autoencoder
from autoencoders.utils import Cache, Sparsifier


@hydra.main(config_path="conf", config_name="train", version_base=None)
def main(cfg: DictConfig) -> None:
    opt_einsum.strategy = "auto-hq"

    base = cfg.model_name.lower().split("/")[-1]
    cache_path = ACTIVATIONS / f"{base}-l{cfg.hook_layer:02d}-{cfg.hook_target}"
    cache = Cache(cache_path, batch_size=cfg.data.batch_size,
                  model_name=cfg.model_name, layer=cfg.hook_layer, hook_target=cfg.hook_target)

    # Peek the first batch for d_model + dtype; the AE inherits both directly from the data.
    peek_acts, _ = next(iter(cache))                                        # (bs, d_model)

    autoencoder = Autoencoder.from_config(
        d_model=peek_acts.shape[-1],
        layer=cfg.hook_layer,
        hook_target=cfg.hook_target,
        **OmegaConf.to_container(cfg.autoencoder, resolve=True),
    ).cuda().type(peek_acts.dtype)

    # Muon handles 2D weights; AdamW picks up any 1D params (e.g. the per-composite Hoyer offset).
    weights = [p for p in autoencoder.parameters() if p.dim() == 2]
    scalars = [p for p in autoencoder.parameters() if p.dim() == 1]
    optimizers = [Muon(weights, lr=cfg.muon_lr, weight_decay=0)]
    if scalars:
        optimizers.append(torch.optim.AdamW(scalars, lr=cfg.muon_lr, weight_decay=0))
    schedulers = [LinearLR(opt, start_factor=1.0, end_factor=0.0, total_iters=cfg.steps) for opt in optimizers]

    # Top-k by gauge-invariant effective contribution |D[k, j]| · ‖L_j‖·‖R_j‖, not raw |D|.
    # Avoids keeping phantom features (nonzero D, tiny L/R magnitude → no real contribution).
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

    for step, (acts, *_) in progress:                                      # discard token_ids + prov
        acts = acts.to(device, non_blocking=True)
        scale = torch.tensor(min(1.0, step / max(1, cfg.warmup_steps)))     # warmup_steps=0 ⇒ scale=1 from step 0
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
        metrics["train/nnz"] = sparsifier.nnz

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

    if run:
        artifact = wandb.Artifact(autoencoder.config.name, type="autoencoder", metadata=vars(autoencoder.config))
        artifact.add_dir(str(WEIGHTS / base / autoencoder.config.name))
        run.log_artifact(artifact)
        run.finish()


if __name__ == "__main__":
    main()
