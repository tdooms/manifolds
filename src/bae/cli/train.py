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
from collections.abc import Iterable, Mapping

import hydra
import torch
import wandb
from omegaconf import DictConfig, OmegaConf
from torch import Tensor
from torch.backends import opt_einsum
from torch.nn.utils import parametrize
from tqdm import tqdm

from bae import WEIGHTS, Autoencoder
from bae.aurora import Aurora
from bae.composite import Composite, SymmetricComposite, balance_cp_gauge_
from bae.utils import Activations, Sparsifier

_HF_REPO_FMT = os.environ.get("BAE_HF_REPO_FMT")


def _has_cp_factors(autoencoder: Autoencoder) -> bool:
    return isinstance(autoencoder, Composite) and autoencoder.composition is not None


def _scale_solve_mode(value) -> str:
    if isinstance(value, bool):
        return "both" if value else "none"
    if value is None:
        return "none"

    text = str(value).lower().replace("-", "_")
    aliases = {
        "0": "none",
        "false": "none",
        "no": "none",
        "none": "none",
        "off": "none",
        "1": "both",
        "true": "both",
        "yes": "both",
        "on": "both",
        "both": "both",
        "all": "both",
        "step": "step",
        "steps": "step",
        "batch": "step",
        "per_batch": "step",
        "per_step": "step",
        "every_step": "step",
        "final": "final",
        "save": "final",
        "save_only": "final",
        "final_only": "final",
    }
    if text not in aliases:
        expected = ", ".join(sorted({"none", "final", "step", "both"}))
        raise ValueError(f"unknown cp_scale_solve={value!r}; expected one of: {expected}")
    return aliases[text]


def _as_float(value) -> float:
    if isinstance(value, Tensor):
        return value.detach().float().item()
    return float(value)


def _total_norm(tensors: Iterable[Tensor | None]) -> float:
    present = [t for t in tensors if t is not None]
    return torch.nn.utils.get_total_norm(present).item() if present else 0.0


def _save_base(cfg: DictConfig) -> str:
    short = cfg.model_name.lower().split("/")[-1]
    return f"{short}-l{cfg.layer:02d}-{cfg.hook}"


def _load_cache(cfg: DictConfig) -> tuple[Activations, int, torch.dtype]:
    cache = Activations(
        path=pathlib.Path(cfg.activations),
        model_name=cfg.model_name,
        layer=cfg.layer,
        hook=cfg.hook,
        dataset=cfg.data.name,
        subset=cfg.data.subset,
        seq_len=cfg.data.sequence_length,
        batch_size=cfg.data.batch_size,
    )

    target_tokens = int(cfg.data.batch_size) * int(cfg.data.sequence_length)
    needed = int(cfg.steps) * target_tokens
    if cache.total_tokens < needed:
        raise RuntimeError(
            f"cache at {cache.path} has {cache.total_tokens:,} tokens, need {needed:,} "
            f"(steps={cfg.steps} x batch={cfg.data.batch_size} x seq={cfg.data.sequence_length}). "
            "Re-extract with more steps."
        )

    try:
        peek_acts, *_ = next(iter(cache))
    except StopIteration as exc:
        raise RuntimeError(f"cache at {cache.path} has no activation batches") from exc
    return cache, peek_acts.shape[-1], peek_acts.dtype


def _build_autoencoder(cfg: DictConfig, *, d_model: int, dtype: torch.dtype) -> tuple[Autoencoder, dict[str, float]]:
    ae_cfg = OmegaConf.to_container(cfg.autoencoder, resolve=True)
    if not isinstance(ae_cfg, Mapping):
        raise TypeError("cfg.autoencoder must resolve to a mapping")

    autoencoder = Autoencoder.from_config(d_model=d_model, **ae_cfg)
    init_metrics = {}
    if cfg.cp_gauge_init and _has_cp_factors(autoencoder):
        init_metrics = balance_cp_gauge_(
            autoencoder.left.weight.data,
            autoencoder.right.weight.data,
            autoencoder.composition.weight.data,
        )
    return autoencoder.cuda().type(dtype), init_metrics


def _build_optimizers(cfg: DictConfig, autoencoder: Autoencoder, params: list[Tensor]) -> list[torch.optim.Optimizer]:
    if cfg.optimizer == "aurora":
        return [Aurora(params, lr=cfg.muon_lr, weight_decay=cfg.muon_wd)]
    if cfg.optimizer in ("cpaurora", "cpaurora_diag", "cpaurora_sym"):
        if not _has_cp_factors(autoencoder):
            raise ValueError(
                f"optimizer={cfg.optimizer!r} is only valid for CP-factorized autoencoders; "
                f"got kind={autoencoder.config.kind!r}"
            )
        # Lazy import: research-grade CP-factor optimizers live outside the canonical
        # surface, in workspace/research/cp_aurora.py. Wired in here on the autoresearch
        # branch only — canonical cp-aurora branch raises on these optimizer names.
        from workspace.research.cp_aurora import CPAurora, CPAuroraDiagonal, CPAuroraSym
        cp_cls = {
            "cpaurora": CPAurora,
            "cpaurora_diag": CPAuroraDiagonal,
            "cpaurora_sym": CPAuroraSym,
        }[cfg.optimizer]
        composition = autoencoder.composition
        cp = cp_cls(
            autoencoder.left.weight,
            autoencoder.right.weight,
            c_module=composition,
            lr=cfg.muon_lr,
            weight_decay=cfg.cp_aurora_wd_lr,
            eps_M_rel=cfg.cp_aurora_eps_M_rel,
            pp_iterations=cfg.cp_aurora_pp_iterations,
            pp_beta=cfg.cp_aurora_pp_beta,
        )
        aux = Aurora([composition.weight], lr=cfg.muon_lr, weight_decay=cfg.muon_wd)
        return [cp, aux]
    raise ValueError(
        f"unknown optimizer={cfg.optimizer!r}; expected one of: aurora, cpaurora, cpaurora_diag, cpaurora_sym."
    )


def _build_sparsifier(cfg: DictConfig, autoencoder: Autoencoder) -> Sparsifier:
    s = cfg.sparsifier
    return Sparsifier(
        autoencoder.sparsify,
        support=s.support,
        total_steps=cfg.steps,
        warmup=s.warmup,
        finetune=s.finetune,
        row_floor=s.row_floor,
        schedule=s.schedule,
        tail_support=s.tail_support,
        tail_fraction=s.tail_fraction,
        smooth_log_gamma=s.smooth_log_gamma,
    )


def _maybe_solve_scale(autoencoder: Autoencoder, acts: Tensor, *, mode: str, modes: set[str]) -> dict[str, float]:
    if mode in modes and isinstance(autoencoder, SymmetricComposite):
        return autoencoder.solve_composition_scale_(acts)
    return {}


@torch.no_grad()
def _cp_train_metrics(autoencoder: Autoencoder) -> dict[str, float]:
    if not _has_cp_factors(autoencoder):
        return {}

    C = autoencoder.composition.weight.detach().float()
    L = autoencoder.left.weight.detach().float()
    R = autoencoder.right.weight.detach().float()
    c_col_norm = C.norm(dim=0)
    l_norm = L.norm(dim=1)
    r_norm = R.norm(dim=1)
    c_param = (
        autoencoder.composition.parametrizations.weight.original
        if parametrize.is_parametrized(autoencoder.composition, "weight")
        else autoencoder.composition.weight
    )
    c_grad = c_param.grad
    return {
        "train/c_norm": C.norm().item(),
        "train/c_grad_norm": c_grad.detach().float().norm().item() if c_grad is not None else 0.0,
        "train/c_active_col_frac": (c_col_norm > 0).float().mean().item(),
        "train/c_col_norm_mean": c_col_norm.mean().item(),
        "train/l_row_norm_mean": l_norm.mean().item(),
        "train/r_row_norm_mean": r_norm.mean().item(),
        "train/lr_balance_max_abs": (l_norm - r_norm).abs().max().item(),
    }


def _update_norm(params: list[Tensor], snapshots: list[Tensor], *, device: torch.device) -> float:
    upd_sq = torch.zeros((), device=device)
    for p, before in zip(params, snapshots, strict=True):
        upd_sq = upd_sq + (p.detach() - before).pow(2).sum()
    return upd_sq.sqrt().item()


def _log_step(
    run,
    *,
    step: int,
    autoencoder: Autoencoder,
    metrics: Mapping[str, object],
    scale_metrics: Mapping[str, float],
    train_metrics: Mapping[str, float],
) -> None:
    if not run:
        return
    payload = {f"train/{key}": _as_float(value) for key, value in metrics.items()}
    payload.update(train_metrics)
    payload.update({f"train/{key}": value for key, value in scale_metrics.items()})
    payload.update(_cp_train_metrics(autoencoder))
    run.log(payload, step=step, commit=True)


def _save_and_publish(
    cfg: DictConfig,
    *,
    autoencoder: Autoencoder,
    save_base: str,
    save_dir: pathlib.Path,
    run,
    final_scale_metrics: Mapping[str, float],
) -> None:
    saved = autoencoder.save(save_dir)
    source = {"model_name": cfg.model_name, "layer": cfg.layer, "hook": cfg.hook}
    (saved / "source.json").write_text(json.dumps(source, indent=2))

    if cfg.push_to_hub:
        if not _HF_REPO_FMT:
            raise RuntimeError("set BAE_HF_REPO_FMT (e.g. '<your-org>/{base}-scope') to push_to_hub")
        autoencoder.push(saved, repo=_HF_REPO_FMT.format(base=save_base))

    if cfg.promote:
        dst = WEIGHTS / save_base / "production" / autoencoder.name
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(saved, dst)

    if not run:
        return
    for key, value in final_scale_metrics.items():
        run.summary[f"final/{key}"] = value
    artifact = wandb.Artifact(
        autoencoder.name,
        type="autoencoder",
        metadata=vars(autoencoder.config) | source,
    )
    artifact.add_dir(str(saved))
    run.log_artifact(artifact)
    run.finish()


@hydra.main(config_path="conf", config_name="train", version_base=None)
def main(cfg: DictConfig) -> None:
    opt_einsum.strategy = "auto-hq"
    torch.manual_seed(cfg.seed)

    save_base = _save_base(cfg)
    cache, d_model, dtype = _load_cache(cfg)
    autoencoder, init_metrics = _build_autoencoder(cfg, d_model=d_model, dtype=dtype)

    save_dir = WEIGHTS / save_base / autoencoder.name
    if (save_dir / "model.safetensors").exists():
        raise FileExistsError(
            f"weights already exist at {save_dir}/model.safetensors. "
            "Delete the directory or change `autoencoder.tags=` to differentiate this run."
        )

    params = list(autoencoder.parameters())
    optimizers = _build_optimizers(cfg, autoencoder, params)
    sparsifier = _build_sparsifier(cfg, autoencoder)
    scale_solve_mode = _scale_solve_mode(cfg.cp_scale_solve)

    run = None
    if cfg.project:
        run = wandb.init(
            project=cfg.project,
            name=f"{save_base}-{autoencoder.name}",
            dir="data/logs",
            config=OmegaConf.to_container(cfg, resolve=True),
        )
        for key, value in init_metrics.items():
            run.summary[f"init/{key}"] = value

    device = next(autoencoder.parameters()).device
    progress = tqdm(zip(range(cfg.steps), cache, strict=False), total=cfg.steps)
    last_acts = None

    for step, (acts, *_) in progress:
        sparsifier.step(optimizers)
        acts = acts.to(device, non_blocking=True)
        last_acts = acts

        scale_metrics = _maybe_solve_scale(
            autoencoder,
            acts,
            mode=scale_solve_mode,
            modes={"step", "both"},
        )
        loss, metrics = autoencoder.loss_fn(acts)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"step {step}: non-finite loss = {loss.item()}")

        for opt in optimizers:
            opt.zero_grad()
        loss.backward()

        snapshots = [p.detach().clone() for p in params] if run else []
        for opt in optimizers:
            opt.step()
        sparsifier.project(optimizers)

        progress.set_description(
            f"loss = {_as_float(loss):.5f} | "
            f"mse = {_as_float(metrics['mse']):.5f} | "
            f"support = {sparsifier.support:.3f}"
        )

        train_metrics = {}
        if run:
            train_metrics = {
                "train/loss": loss.item(),
                "train/learning_rate": optimizers[0].param_groups[0]["lr"],
                "train/support": sparsifier.support,
                "train/grad_norm": _total_norm(p.grad for p in params),
                "train/weight_norm": _total_norm(p.data for p in params),
                "train/upd_fnorm": _update_norm(params, snapshots, device=device),
            }
        _log_step(
            run,
            step=step,
            autoencoder=autoencoder,
            metrics=metrics,
            scale_metrics=scale_metrics,
            train_metrics=train_metrics,
        )

    if last_acts is None:
        raise RuntimeError("training produced no batches")

    sparsifier.freeze()
    final_scale_metrics = _maybe_solve_scale(
        autoencoder,
        last_acts,
        mode=scale_solve_mode,
        modes={"final", "step", "both"},
    )
    _save_and_publish(
        cfg,
        autoencoder=autoencoder,
        save_base=save_base,
        save_dir=save_dir,
        run=run,
        final_scale_metrics=final_scale_metrics,
    )


if __name__ == "__main__":
    main()
