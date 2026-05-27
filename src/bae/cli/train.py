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
from torch import Tensor
from torch.backends import opt_einsum
from tqdm import tqdm

from bae import WEIGHTS, Autoencoder
from bae.aurora import Aurora
from bae.composite import Composite, balance_cp_gauge_
from bae.utils import Activations, Sparsifier

_HF_REPO_FMT = os.environ.get("BAE_HF_REPO_FMT")


def _build_optimizers(cfg: DictConfig, autoencoder: Autoencoder) -> list[torch.optim.Optimizer]:
    """Dispatch over `cfg.optimizer`. Canonical = Aurora on all matrix params.

    Research-grade CP-factor variants (`cpaurora*`) live in
    `workspace/research/cp_aurora.py` and are wired in by lazy import. Free
    function (not a classmethod) because the class isn't known until the
    config string is parsed — registry, not factory.
    """
    params = list(autoencoder.parameters())
    if cfg.optimizer == "aurora":
        return [Aurora(params, lr=cfg.muon_lr, weight_decay=cfg.muon_wd)]
    if cfg.optimizer in ("cpaurora", "cpaurora_diag", "cpaurora_sym"):
        if not isinstance(autoencoder, Composite) or autoencoder.composition is None:
            raise ValueError(
                f"optimizer={cfg.optimizer!r} requires a CP-factorized AE; "
                f"got kind={autoencoder.config.kind!r}"
            )
        from workspace.research.cp_aurora import CPAurora, CPAuroraDiagonal, CPAuroraSym
        cp_cls = {
            "cpaurora": CPAurora,
            "cpaurora_diag": CPAuroraDiagonal,
            "cpaurora_sym": CPAuroraSym,
        }[cfg.optimizer]
        composition = autoencoder.composition
        cp = cp_cls(
            autoencoder.left.weight, autoencoder.right.weight, c_module=composition,
            lr=cfg.muon_lr, weight_decay=cfg.cp_aurora_wd_lr,
            eps_M_rel=cfg.cp_aurora_eps_M_rel,
            pp_iterations=cfg.cp_aurora_pp_iterations,
            pp_beta=cfg.cp_aurora_pp_beta,
        )
        return [cp, Aurora([composition.weight], lr=cfg.muon_lr, weight_decay=cfg.muon_wd)]
    raise ValueError(
        f"unknown optimizer={cfg.optimizer!r}; expected aurora / cpaurora{{,_diag,_sym}}."
    )


@hydra.main(config_path="conf", config_name="train", version_base=None)
def main(cfg: DictConfig) -> None:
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
    init_metrics = {}
    if cfg.cp_gauge_init and isinstance(autoencoder, Composite) and autoencoder.composition is not None:
        init_metrics = balance_cp_gauge_(
            autoencoder.left.weight.data,
            autoencoder.right.weight.data,
            autoencoder.composition.weight.data,
        )

    save_dir = WEIGHTS / save_base / autoencoder.name
    if (save_dir / "model.safetensors").exists():
        raise FileExistsError(
            f"weights already exist at {save_dir}/model.safetensors. "
            "Delete the directory or change `autoencoder.tags=` to differentiate this run."
        )

    optimizers = _build_optimizers(cfg, autoencoder)
    sparsifier = Sparsifier.from_config(cfg.sparsifier, autoencoder, total_steps=cfg.steps)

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

    # Compile the train step once; model + optimizers captured in the closure.
    # Decorators on model methods would re-guard against `self`-mutation each step
    # and trigger silent recompiles; compiling the outer step is the modern shape.
    # `opt.step()` stays outside — Aurora's @torch.no_grad polar would graph-break.
    @torch.compile
    def train_step(acts: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
        loss, metrics = autoencoder.loss_fn(acts)
        loss.backward()
        return loss, metrics

    progress = tqdm(zip(range(cfg.steps), cache, strict=False), total=cfg.steps)
    steps_taken = 0
    for step, (acts, *_) in progress:
        sparsifier.step(optimizers)
        loss, metrics = train_step(acts.cuda())
        for opt in optimizers:
            opt.step()
        sparsifier.project(optimizers)

        if run is not None:
            run.log(
                {
                    "train/loss": loss.detach(),
                    "train/support": sparsifier.support,
                    **{f"train/{k}": v.detach() for k, v in metrics.items()},
                },
                step=step,
            )
        steps_taken += 1

    if steps_taken == 0:
        raise RuntimeError("training produced no batches")
    sparsifier.freeze()

    saved = autoencoder.save(save_dir)
    source = {"model_name": cfg.model_name, "layer": cfg.layer, "hook": cfg.hook}
    (saved / "source.json").write_text(json.dumps(source, indent=2))

    if cfg.push_to_hub:
        autoencoder.push(saved, repo=_HF_REPO_FMT.format(base=save_base))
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
