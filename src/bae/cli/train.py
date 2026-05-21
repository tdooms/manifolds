"""Train an autoencoder on a pre-extracted activation cache.

    uv run train activations=data/activations/qwen3.5-0.8b-l18-mlp  # required
    uv run train --multirun autoencoder.alpha=0.0,0.1,0.5       # Hydra sweep

``cfg.activations`` must point at a directory built by ``uv run extract`` (text) or
``uv run extract-vision`` (vision); the manifest is validated against ``model_name``,
``layer``, ``hook``, ``data.name``, ``data.subset``, ``data.sequence_length`` and any
mismatch crashes immediately. There is no fall-through.

Saves to ``artifacts/weights/<model_short>-l<NN>-<hook>/<ae.name>/``. A sibling ``source.json``
records ``model_name`` / ``layer`` / ``hook`` so the dashboard can find the matching cache.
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
from tqdm import tqdm

from bae import WEIGHTS, Autoencoder
from bae.aurora import Aurora
from bae.cp_aurora import CPAurora, CPAuroraDiagonal, CPAuroraSym
from bae.utils import Activations, Sparsifier

_HF_REPO_FMT = os.environ.get("BAE_HF_REPO_FMT")                            # required only when cfg.push_to_hub


@hydra.main(config_path="conf", config_name="train", version_base=None)
def main(cfg: DictConfig) -> None:
    opt_einsum.strategy = "auto-hq"
    torch.manual_seed(cfg.seed)                                             # AE init + any torch-side randomness

    short = cfg.model_name.lower().split("/")[-1]
    save_base = f"{short}-l{cfg.layer:02d}-{cfg.hook}"
    target_tokens = cfg.data.batch_size * cfg.data.sequence_length

    cache = Activations(
        path=pathlib.Path(cfg.activations),                                 # Hydra MISSING → raises if unset
        model_name=cfg.model_name, layer=cfg.layer, hook=cfg.hook,
        dataset=cfg.data.name, subset=cfg.data.subset,
        seq_len=cfg.data.sequence_length, batch_size=cfg.data.batch_size,
    )
    needed = cfg.steps * target_tokens
    assert cache.total_tokens >= needed, (
        f"cache at {cache.path} has {cache.total_tokens:,} tokens, need {needed:,} "
        f"(steps={cfg.steps} × batch={cfg.data.batch_size} × seq={cfg.data.sequence_length}). "
        f"Re-extract with more steps."
    )
    peek_acts, *_ = next(iter(cache))                                       # validates manifest + reads dtype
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

    # Every AE parameter is a 2-D ``nn.Linear(bias=False)`` weight → one optimizer suffices.
    # Aurora = Muon + row-norm uniformisation; isotropic leverage is the right fit for
    # the density penalty (applied from step 0 without warmup).
    params = list(autoencoder.parameters())
    cp_kinds = {"cpaurora", "cpaurora_diag", "cpaurora_sym"}
    if cfg.optimizer in cp_kinds and autoencoder.config.kind in ("composite", "quadratic"):
        # CPAurora: Aurora's leverage-uniform polar step inside the CP storage
        # pullback metric, on (left, right). The composition factor stays on
        # Aurora to avoid dense polar fighting the sparsifier's sparse support
        # during anneal. WD on (L, R_W) is 0 by default — factorwise WD on CP
        # storage is not gauge-invariant; see cp_aurora.py docstring.
        #
        # cpaurora_diag: diagonal-only ablation. Per-atom scale s = ‖C_·a‖‖R_a‖
        # for L (symmetric for R), no off-diagonal Khatri-Rao rotation. Tests
        # whether the dense (R×R) rank metric is load-bearing.
        #
        # cpaurora_sym: symmetric (quadratic-form) pullback. Matvec-based
        # M_sym⁻¹ᐟ² via Chebyshev on the (R·d_m) operator (no precomputed R×R).
        # ~2–3× cost over storage CPAurora; more faithful to what the bilinear
        # activation actually sees.
        L_p, R_p = autoencoder.left.weight, autoencoder.right.weight
        C_p = autoencoder.composition.weight
        if cfg.optimizer == "cpaurora":
            cp = CPAurora(L_p, R_p, context=C_p,
                          lr=cfg.muon_lr, weight_decay=cfg.cp_aurora_wd_lr,
                          eps_M_rel=cfg.cp_aurora_eps_M_rel,
                          pp_iterations=cfg.cp_aurora_pp_iterations,
                          pp_beta=cfg.cp_aurora_pp_beta)
        elif cfg.optimizer == "cpaurora_sym":
            cp = CPAuroraSym(L_p, R_p, context=C_p,
                             lr=cfg.muon_lr, weight_decay=cfg.cp_aurora_wd_lr,
                             eps_M_rel=cfg.cp_aurora_eps_M_rel,
                             pp_iterations=cfg.cp_aurora_pp_iterations,
                             pp_beta=cfg.cp_aurora_pp_beta)
        else:
            cp = CPAuroraDiagonal(L_p, R_p, context=C_p,
                                  lr=cfg.muon_lr, weight_decay=cfg.cp_aurora_wd_lr,
                                  eps_M_rel=cfg.cp_aurora_eps_M_rel,
                                  pp_iterations=cfg.cp_aurora_pp_iterations,
                                  pp_beta=cfg.cp_aurora_pp_beta)
        aux = Aurora([C_p], lr=cfg.muon_lr, weight_decay=cfg.muon_wd)
        optimizers = [cp, aux]
    else:
        optimizers = [Aurora(params, lr=cfg.muon_lr, weight_decay=cfg.muon_wd)]

    sparsifier = Sparsifier(autoencoder.sparsify, support=cfg.sparsifier.support, total_steps=cfg.steps,
                            warmup=cfg.sparsifier.warmup, finetune=cfg.sparsifier.finetune,
                            row_floor=cfg.sparsifier.row_floor)

    run_name = f"{save_base}-{autoencoder.name}"
    run = (wandb.init(project=cfg.project, name=run_name, dir="data/logs",
                      config=OmegaConf.to_container(cfg, resolve=True))
           if cfg.project else None)

    progress = tqdm(zip(range(cfg.steps), cache, strict=False), total=cfg.steps)  # cache exhaustion ends training early
    device = next(autoencoder.parameters()).device

    for step, (acts, *_) in progress:                                       # provenance ignored at train time
        acts = acts.to(device, non_blocking=True)
        loss, metrics = autoencoder.loss_fn(acts)
        assert torch.isfinite(loss), f"step {step}: non-finite loss = {loss.item()}"

        for opt in optimizers:
            opt.zero_grad()
        loss.backward()
        snapshots = [p.detach().clone() for p in params] if run else []
        for opt in optimizers:
            opt.step()
        sparsifier.step()

        progress.set_description(
            f"loss = {loss:.5f} | mse = {metrics['mse']:.5f} | support = {sparsifier.support:.3f}"
        )
        if run:
            upd_sq = sum(((p - s).pow(2).sum() for p, s in zip(params, snapshots, strict=True)),
                         start=torch.zeros((), device=device))
            run.log({f"train/{k}": v for k, v in metrics.items()} | {
                "train/loss":          loss.item(),
                "train/learning_rate": optimizers[0].param_groups[0]["lr"],
                "train/support":       sparsifier.support,
                "train/grad_norm":     torch.nn.utils.get_total_norm([p.grad for p in params]).item(),
                "train/weight_norm":   torch.nn.utils.get_total_norm([p.data for p in params]).item(),
                "train/upd_fnorm":     upd_sq.sqrt().item(),
            }, step=step, commit=True)

    sparsifier.freeze()
    saved = autoencoder.save(save_dir)
    (saved / "source.json").write_text(json.dumps(
        {"model_name": cfg.model_name, "layer": cfg.layer, "hook": cfg.hook}, indent=2))
    if cfg.push_to_hub:
        assert _HF_REPO_FMT, "set BAE_HF_REPO_FMT (e.g. '<your-org>/{base}-scope') to push_to_hub"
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
