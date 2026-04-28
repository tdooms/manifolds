"""Generate per-composite manifold data for the static frontend.

    uv run render autoencoder.kind=mixed autoencoder.expansion=16 autoencoder.bottleneck=8 autoencoder.hoyer=0.3
    uv run render ... +limit=64       # sample N random alive composites for a smoke test

Reads the cache at ``ACTIVATIONS / <base>-l<NN>-<target>/`` and the AE at
``WEIGHTS / <base> / <ae.config.name>/``. Writes::

    MANIFOLDS / <base> / <ae.config.name> /
        index.json                  composite ids + density + eff_rank + nnz + UMAP/PCA coords
        vocab.json                  token strings indexed by id (only ids that actually appear)
        composite_NNNNN.feather     point cloud (xyz int16, intensity uint8, ctx UInt32 × stride)
        composite_NNNNN.json        eigvals_top, histogram, origin, intensity range, neighbours_top20
"""
import json
import time

import hydra
import torch
from einops import einsum
from loguru import logger
from omegaconf import DictConfig
from sklearn.decomposition import PCA
from transformers import AutoTokenizer
from umap import UMAP

from analysis.manifold import Manifold
from autoencoders import ACTIVATIONS, MANIFOLDS, Autoencoder
from autoencoders.utils import Cache

STEPS = 64


@hydra.main(config_path="conf", config_name="train", version_base=None)
@torch.no_grad()
def main(cfg: DictConfig) -> None:
    t0 = time.time()

    ae = Autoencoder.load(
        cfg.model_name, cfg.autoencoder.kind, layer=cfg.hook_layer,
        expansion=cfg.autoencoder.expansion, version=cfg.autoencoder.version,
        bottleneck=cfg.autoencoder.bottleneck, hoyer=cfg.autoencoder.hoyer,
        tags=tuple(cfg.autoencoder.tags),
    ).cuda().float()
    ae.canonicalize()
    down, left, right = ae.down.weight, ae.left.weight, ae.right.weight

    base = cfg.model_name.lower().split("/")[-1]
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    cache = Cache(
        ACTIVATIONS / f"{base}-l{cfg.hook_layer:02d}-{cfg.hook_target}",
        batch_size=cfg.data.batch_size * cfg.data.sequence_length,
        model_name=cfg.model_name, layer=cfg.hook_layer, hook_target=cfg.hook_target,
    )

    nnz_per = (down.abs() > 1e-10).sum(-1)
    alive = ((down.norm(dim=-1) > 1e-8) & (nnz_per >= 3)).cpu().nonzero().flatten()
    n_alive = len(alive)
    limit = cfg.get("limit", n_alive)
    if limit < n_alive:
        rng = torch.Generator().manual_seed(0)
        alive = alive[torch.randperm(n_alive, generator=rng)[:limit]]
    composite_ids = alive.tolist()
    logger.info(f"alive {n_alive} (rendering {len(composite_ids)})   cum {time.time()-t0:.1f}s")

    forms = []
    for k in composite_ids:
        inds = down[k].abs().argsort(descending=True)[:nnz_per[k].item()]
        sym = einsum(down[k, inds], left[inds], right[inds], "n, n a, n b -> a b")
        forms.append(0.5 * (sym + sym.T))
    forms = torch.stack(forms)
    logger.info(f"forms built ({forms.shape[0]} × {forms.shape[1]}²)   cum {time.time()-t0:.1f}s")

    m = Manifold(ae, cache, forms, steps=STEPS)
    logger.info(f"streamed cache, k={m.feats.shape[1]} × {len(composite_ids)} composites   cum {time.time()-t0:.1f}s")

    out = MANIFOLDS / base / ae.config.name
    active_ids = m.dump(out, cache.sequences, composite_ids)
    logger.info(f"per-composite dump done   cum {time.time()-t0:.1f}s")

    nbr_idx, nbr_cos = m.neighbours(top=20)
    for i, cid in enumerate(composite_ids):
        path = out / f"composite_{cid:05d}.json"
        meta = json.loads(path.read_text())
        meta["neighbours_top20"] = [
            [int(composite_ids[j]), float(c)]
            for j, c in zip(nbr_idx[i].tolist(), nbr_cos[i].tolist())
        ]
        path.write_text(json.dumps(meta, indent=2))

    # Density = (||h||_1 / ||h||_2 − 1) / (√n − 1). Sparse ⇒ 0; uniform ⇒ 1.
    n = m.n_tokens
    density = ((m.h_abs_sum / m.h_sq_sum.sqrt().clamp_min(1e-10) - 1.0)
               / (n**0.5 - 1.0)).clamp(min=0, max=1).tolist()
    abs_eig = m.eigvals.abs()
    eff_ranks = (abs_eig.sum(dim=-1).square()
                 / abs_eig.square().sum(dim=-1).clamp_min(1e-12)).tolist()

    # Top-20 |λ| as fingerprint — most composites are near-orthogonal in form-space,
    # so a richer fingerprint wouldn't help UMAP cluster anything anyway.
    fp = abs_eig.topk(20, dim=-1).values.tolist()
    pca2 = PCA(n_components=2).fit_transform(fp).tolist()
    umap2 = UMAP(n_components=2, random_state=0,
                 n_neighbors=min(15, len(composite_ids) - 1)).fit_transform(fp).tolist()
    logger.info(f"UMAP + PCA done   cum {time.time()-t0:.1f}s")

    (out / "index.json").write_text(json.dumps({
        "model_name": cfg.model_name,
        "autoencoder": ae.config.name,
        "ids": composite_ids,
        "density": {int(cid): float(density[i]) for i, cid in enumerate(composite_ids)},
        "eff_rank": {int(cid): float(eff_ranks[i]) for i, cid in enumerate(composite_ids)},
        "nnz": {int(cid): int(nnz_per[cid].item()) for cid in composite_ids},
        "umap_xy": {int(cid): umap2[i] for i, cid in enumerate(composite_ids)},
        "pca_xy": {int(cid): pca2[i] for i, cid in enumerate(composite_ids)},
    }, indent=2))

    vocab = {int(t): tokenizer.decode([int(t)]).replace("\n", " ⏎ ").replace("\t", " ⇥ ")
             for t in sorted(active_ids)}
    (out / "vocab.json").write_text(json.dumps(vocab))
    logger.info(f"done   {len(composite_ids)} composites, |vocab|={len(vocab)}   total {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
