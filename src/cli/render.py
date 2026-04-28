"""Generate per-composite manifold data for the static frontend.

    uv run render autoencoder.kind=mixed autoencoder.expansion=8 autoencoder.bottleneck=8 autoencoder.hoyer=0.3

Reads the cache at ``ACTIVATIONS / <base>-l<NN>-<target>/`` and the AE at
``WEIGHTS / <base> / <ae.config.name>/``. Writes::

    MANIFOLDS / <base> / <ae.config.name> /
        index.json                          # ranked / random groupings + scores
        composite_NNNNN.feather             # point cloud
        composite_NNNNN.json                # eigvals, feature indices/weights/densities, arrows

The frontend (separate code) consumes that folder. No HTML, no plotly serialization here.
"""
import json
import time

import hydra
import torch
from einops import einsum
from omegaconf import DictConfig
from transformers import AutoTokenizer

from analysis.manifold import Manifold
from autoencoders import ACTIVATIONS, MANIFOLDS, Autoencoder
from autoencoders.utils import Cache

STEPS, HOYER_STEPS = 128, 16


@hydra.main(config_path="conf", config_name="train", version_base=None)
def main(cfg: DictConfig) -> None:
    torch.set_grad_enabled(False)
    t0 = time.time()
    n_ranked = cfg.get("n_ranked", 12)
    n_random = cfg.get("n_random", 12)

    ae = Autoencoder.load(
        cfg.model_name, cfg.autoencoder.kind, layer=cfg.hook_layer,
        expansion=cfg.autoencoder.expansion, version=cfg.autoencoder.version,
        bottleneck=cfg.autoencoder.bottleneck, hoyer=cfg.autoencoder.hoyer,
        tags=tuple(cfg.autoencoder.tags),
    ).cuda().float()
    ae.canonicalize()                                                       # canonical down for top-k + arrows
    down, left, right = ae.down.weight, ae.left.weight, ae.right.weight

    base = cfg.model_name.lower().split("/")[-1]
    cache_path = ACTIVATIONS / f"{base}-l{cfg.hook_layer:02d}-{cfg.hook_target}"
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    cache = Cache(cache_path, batch_size=cfg.data.batch_size * cfg.data.sequence_length,
                  model_name=cfg.model_name, layer=cfg.hook_layer, hook_target=cfg.hook_target)

    # Composite Hoyer pre-pass — same quantity the loss optimises.
    sum_abs = torch.zeros(down.shape[0], device=down.device)
    sum_sq = torch.zeros(down.shape[0], device=down.device)
    n = 0
    for _, (acts, _, _) in zip(range(HOYER_STEPS), cache):
        x = acts.to(down.device, non_blocking=True).float()
        h = (x @ left.T) * (x @ right.T) @ down.T                           # (n_tokens, d_composites)
        sum_abs += h.abs().sum(0)
        sum_sq += h.square().sum(0)
        n += h.shape[0]
    hoyer = (sum_abs / sum_sq.sqrt().clamp_min(1e-10) - 1.0) / (n**0.5 - 1.0)
    print(f"hoyer pre-pass done   cum {time.time()-t0:.1f}s", flush=True)

    # Rank live composites by their own Hoyer (lowest = most selective)
    active = down.abs() > 1e-10
    nnz_per = active.sum(-1)
    alive = ((down.norm(dim=-1) > 1e-8) & (nnz_per >= 3)).cpu()
    score = torch.where(alive, hoyer.cpu(), torch.tensor(2.0))
    ok = alive.nonzero().flatten()
    rng = torch.Generator().manual_seed(0)
    ranked = ok[score[ok].topk(min(n_ranked, len(ok)), largest=False).indices].tolist()
    rand = ok[torch.randperm(len(ok), generator=rng)[:n_random]].tolist()
    composite_ids = ranked + rand
    print(f"picked {len(ranked)} ranked + {len(rand)} random   cum {time.time()-t0:.1f}s", flush=True)

    forms = []
    for k in composite_ids:
        inds = down[k].abs().argsort(descending=True)[:nnz_per[k].item()]
        sym = einsum(down[k, inds], left[inds], right[inds], "n, n a, n b -> a b")
        forms.append(0.5 * (sym + sym.T))
    forms_stack = torch.stack(forms)

    m = Manifold(ae, cache, forms_stack, steps=STEPS)
    print(f"streamed cache, {m.intensity.shape[0]:,} valid tokens   cum {time.time()-t0:.1f}s", flush=True)

    out = MANIFOLDS / base / ae.config.name
    m.dump(out, cache.sequences, tokenizer, composite_ids)

    # Composite-composite similarity for the dashboard heatmap (Frobenius cosine on B_k).
    flat = forms_stack.flatten(1)
    norms = flat.norm(dim=-1).clamp_min(1e-10)
    similarity = (flat @ flat.T) / (norms[:, None] * norms[None, :])
    (out / "similarity.json").write_text(json.dumps({
        "ids": composite_ids,
        "matrix": similarity.cpu().tolist(),
    }, indent=2))

    top_eigvals = m.eigvals.abs().amax(dim=-1).cpu().tolist()
    (out / "index.json").write_text(json.dumps({
        "model_name": cfg.model_name,
        "autoencoder": ae.config.name,
        "ranked": ranked,
        "random": rand,
        "scores": {int(k): float(score[k]) for k in composite_ids},
        "top_eigvals": {int(cid): float(top_eigvals[i]) for i, cid in enumerate(composite_ids)},
        "nnz": {int(cid): int(nnz_per[cid].item()) for cid in composite_ids},
    }, indent=2))
    print(f"done   wrote {len(composite_ids)} composites to {out}   total {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
