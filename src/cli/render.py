"""Generate per-composite manifold data for the static frontend.

    uv run render autoencoder.kind=mixed autoencoder.expansion=16 autoencoder.bottleneck=8 autoencoder.hoyer=0.3
    uv run render ... +limit=64       # sample N random alive composites for a smoke test

Reads the cache at ``ACTIVATIONS / <base>-l<NN>-<target>/`` and the AE at
``WEIGHTS / <base> / <ae.config.name>/``. Writes::

    MANIFOLDS / <base> / <ae.config.name> /
        index.json                  ids + density + eff_rank + nnz + UMAP/PCA coords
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
from transformers import AutoTokenizer
from umap import UMAP

from analysis.manifold import Manifold, topK_eigh
from autoencoders import ACTIVATIONS, MANIFOLDS, Autoencoder
from autoencoders.utils import Cache

STEPS = 64
TOPK = 64                                                                       # forms have rank ≤ 2·nnz_per ≪ 64; exact, not approximate.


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
    device = down.device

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
    m = len(composite_ids)
    logger.info(f"alive {n_alive} (rendering {m})   cum {time.time()-t0:.1f}s")

    # Build forms in chunks and reduce to top-K eigvecs in-place. Forms are never
    # all on GPU at once — peak is one chunk's worth (m_chunk · d² · 4 ≈ 1 GB).
    # The reduction is exact since rank(B) ≤ 2·nnz_per ≤ TOPK.
    d_model = left.shape[1]
    class ChunkedForms:
        def __init__(self):
            self.m = m
        def __call__(self, s, e):
            forms = torch.empty(e - s, d_model, d_model, device=device)
            for j, k in enumerate(composite_ids[s:e]):
                inds = down[k].abs().argsort(descending=True)[:nnz_per[k].item()]
                sym = einsum(down[k, inds], left[inds], right[inds], "n, n a, n b -> a b")
                forms[j] = 0.5 * (sym + sym.T)
            return forms

    eigvals, Utop, Ltop = topK_eigh(ChunkedForms(), TOPK, chunk=128)
    logger.info(f"eigh + top-{TOPK} done ({m} composites)   cum {time.time()-t0:.1f}s")

    m_obj = Manifold(ae, cache, Utop, Ltop, eigvals, steps=STEPS)
    logger.info(f"streamed cache, k={m_obj.feats.shape[1]} × {m} composites   "
                f"cum {time.time()-t0:.1f}s")

    out = MANIFOLDS / base / ae.config.name
    active_ids = m_obj.dump(out, cache.sequences, composite_ids)
    logger.info(f"dump done   cum {time.time()-t0:.1f}s")

    # Density = (||h||₁ / ||h||₂ − 1) / (√n − 1). Sparse ⇒ 0; uniform ⇒ 1.
    n = m_obj.n_tokens
    density = ((m_obj.h_abs_sum / m_obj.h_sq_sum.sqrt().clamp_min(1e-10) - 1.0)
               / (n**0.5 - 1.0)).clamp(min=0, max=1).tolist()
    abs_eig = m_obj.eigvals.abs()
    sq_eig_sum = abs_eig.square().sum(dim=-1)                                   # ‖B_k‖²_F
    eff_ranks = (abs_eig.sum(dim=-1).square() / sq_eig_sum.clamp_min(1e-12)).tolist()
    # Wick-corrected self-Gram for x ~ N(0, I): E[(xᵀBx)²] = tr(B)² + 2‖B‖²_F.
    # Diagonal of analysis.similarity.gram(ae, ae); the data-aware importance.
    wick = m_obj.eigvals.sum(-1).square() + 2 * sq_eig_sum
    importance = (wick / wick.sum()).tolist()

    # Top-20 |λ| as fingerprint. Most composites are near-orthogonal in form-space
    # so a richer fingerprint wouldn't help UMAP cluster anything anyway.
    fp = abs_eig.topk(20, dim=-1).values.tolist()
    umap2 = UMAP(n_components=2, random_state=0, spread=10.0,
                 n_neighbors=min(15, m - 1)).fit_transform(fp).tolist()
    logger.info(f"UMAP done   cum {time.time()-t0:.1f}s")

    (out / "index.json").write_text(json.dumps({
        "model_name": cfg.model_name,
        "autoencoder": ae.config.name,
        "ids": composite_ids,
        "density": {int(cid): float(density[i]) for i, cid in enumerate(composite_ids)},
        "eff_rank": {int(cid): float(eff_ranks[i]) for i, cid in enumerate(composite_ids)},
        "importance": {int(cid): float(importance[i]) for i, cid in enumerate(composite_ids)},
        "nnz": {int(cid): int(nnz_per[cid].item()) for cid in composite_ids},
        "umap_xy": {int(cid): umap2[i] for i, cid in enumerate(composite_ids)},
    }, indent=2))

    vocab = {int(t): tokenizer.decode([int(t)]).replace("\n", " ⏎ ").replace("\t", " ⇥ ")
             for t in sorted(active_ids)}
    (out / "vocab.json").write_text(json.dumps(vocab))
    logger.info(f"done   {m} composites, |vocab|={len(vocab)}   total {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
