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
from bae.composite import Composite, balance_cp_gauge_
from bae.utils import Activations, Aurora, Sparsifier

_HF_REPO_FMT = os.environ.get("BAE_HF_REPO_FMT")


def _build_optimizers(cfg: DictConfig, autoencoder: Autoencoder) -> list[torch.optim.Optimizer]:
    """Dispatch over `cfg.optimizer`. Canonical = Aurora on all matrix params.

    The research-grade CP-factor variants (`cpaurora*`) were extracted to the
    standalone `tensor-optimizers` repo; `aurora` is the only value here.
    """
    params = list(autoencoder.parameters())
    if cfg.optimizer == "aurora":
        return [Aurora(params, lr=cfg.lr, weight_decay=cfg.wd)]
    if cfg.optimizer == "naturalcp":
        if not isinstance(autoencoder, Composite) or autoencoder.composition is None:
            raise ValueError(f"optimizer=naturalcp requires a CP-factorized AE; got kind={autoencoder.config.kind!r}")
        from tensor_optimizers import NaturalCP  # ty: ignore[unresolved-import]
        return [NaturalCP(
            autoencoder.left.weight, autoencoder.right.weight, autoencoder.composition.weight,
            lr=cfg.lr, weight_decay=cfg.wd,
        )]
    if cfg.optimizer == "cpaurora":
        if not isinstance(autoencoder, Composite) or autoencoder.composition is None:
            raise ValueError(f"optimizer=cpaurora requires a CP-factorized AE; got kind={autoencoder.config.kind!r}")
        from tensor_optimizers import CPAurora  # ty: ignore[unresolved-import]
        # CP-metric on (L, R_W) with the parametrize-masked C Gram; C itself via Aurora
        # (the proven sparsified-composite recipe: don't polar-step a masked factor).
        cp = CPAurora(autoencoder.left.weight, autoencoder.right.weight,
                      c_module=autoencoder.composition, lr=cfg.lr)
        return [cp, Aurora([autoencoder.composition.weight], lr=cfg.lr, weight_decay=cfg.wd)]
    if cfg.optimizer == "cpaurora_diag":
        if not isinstance(autoencoder, Composite) or autoencoder.composition is None:
            raise ValueError(
                f"optimizer=cpaurora_diag requires a CP-factorized AE; got kind={autoencoder.config.kind!r}"
            )
        from tensor_optimizers import CPAuroraDiagonal  # ty: ignore[unresolved-import]
        # Aurora + the cheap per-atom diagonal CP curvature on (L, R_W); C via Aurora.
        # Same lr/wd as plain aurora — a clean drop-in (reduces to aurora if curvature flat).
        cp = CPAuroraDiagonal(autoencoder.left.weight, autoencoder.right.weight,
                              c_module=autoencoder.composition, lr=cfg.lr, weight_decay=cfg.wd)
        return [cp, Aurora([autoencoder.composition.weight], lr=cfg.lr, weight_decay=cfg.wd)]
    raise ValueError(f"unknown optimizer={cfg.optimizer!r}; expected aurora / naturalcp / cpaurora / cpaurora_diag.")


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
    if cfg.cp_gauge_init and isinstance(autoencoder, Composite) and autoencoder.composition is not None:
        balance_cp_gauge_(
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
    sparsifier = Sparsifier(autoencoder.sparsify, total_steps=cfg.steps, **cfg.sparsifier)

    run = None
    if cfg.project:
        run = wandb.init(
            project=cfg.project,
            name=f"{save_base}-{autoencoder.name}",
            dir="data/logs",
            config=OmegaConf.to_container(cfg, resolve=True),
        )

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
