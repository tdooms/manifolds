"""Generate manifold dashboards for the top-ranked + random-eligible composites of one AE.

    uv run python workspace/transient/manifold.py

Single entry point for batch-rendering. All compute and rendering goes through
``analysis.manifold.Manifold`` — the same class used interactively. Outputs to
``artifacts/manifolds/composite/{ranked,random}/composite_NNNNN.html``.
"""
import pathlib
import time

import torch
from einops import einsum
from transformers import AutoTokenizer

from analysis.manifold import Manifold
from autoencoders import Autoencoder
from autoencoders.utils.cache import CachedSampler

N_RENDER    = 12
STEPS       = 128
HOYER_STEPS = 16

torch.set_grad_enabled(False)
t0 = time.time()

ae = Autoencoder.load("Qwen/Qwen3-0.6B-Base", "mixed", layer=18,
                     expansion=16, bottleneck=4, hoyer=0.1).cuda().float()
down, left, right = ae.down.weight.float(), ae.left.weight.float(), ae.right.weight.float()

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base")
sampler = CachedSampler.open("_activations/qwen3-0.6b-l18-mlp",
                             layer=ae.config.layer, hook_target=ae.config.hook_target)


def build_form(inds, weights):
    f = einsum(weights, left[inds], right[inds], "n, n a, n b -> a b")
    return 0.5 * (f + f.T)


def feature_hoyer(steps):
    """Per-feature Hoyer density across pos≥1 tokens. Low = sparse — same quantity training optimises."""
    sum_abs = torch.zeros(down.shape[1], device=down.device)
    sum_sq  = torch.zeros(down.shape[1], device=down.device)
    n = 0
    for _, (acts, batch) in zip(range(steps), sampler):
        mask = batch["attention_mask"].bool()
        x = ae.preprocess(acts.float()).flatten(0, -2)[mask.flatten()]
        f = (x @ left.T) * (x @ right.T)
        sum_abs += f.abs().sum(0)
        sum_sq  += f.square().sum(0)
        n += f.shape[0]
    return (sum_abs / sum_sq.sqrt().clamp_min(1e-10) - 1.0) / (n**0.5 - 1.0)


def pick(hoyer):
    """Rank live composites by min Hoyer across constituent features (low = ≥1 sparse feature)."""
    active = down.abs() > 1e-10
    nnz    = active.sum(-1)
    alive  = (down.norm(dim=-1) > 1e-8) & (nnz >= 3)
    padded = torch.where(active, hoyer.unsqueeze(0).expand_as(active), torch.tensor(2.0, device=down.device))
    score  = padded.min(-1).values
    score  = torch.where(alive, score, torch.tensor(2.0, device=down.device)).cpu()
    ok     = alive.cpu().nonzero().flatten()
    rng    = torch.Generator().manual_seed(0)
    ranked = ok[score[ok].topk(min(N_RENDER, len(ok)), largest=False).indices].tolist()
    rand   = ok[torch.randperm(len(ok), generator=rng)[:N_RENDER]].tolist()
    return ranked, rand, score, nnz.cpu().tolist()


hoyer = feature_hoyer(HOYER_STEPS)
print(f"hoyer pre-pass done   cum {time.time()-t0:.1f}s", flush=True)
ranked, rand, score, nnz_list = pick(hoyer)
jobs = [(group, k) for group, ks in (("ranked", ranked), ("random", rand)) for k in ks]
print(f"picked {len(ranked)} ranked + {len(rand)} random   cum {time.time()-t0:.1f}s", flush=True)

forms, features = [], []
for _, k in jobs:
    inds = down[k].abs().argsort(descending=True)[:nnz_list[k]]
    forms.append(build_form(inds, down[k, inds]))
    features.append({"weights": down[k, inds], "left": left[inds], "right": right[inds], "indices": inds})

m = Manifold(ae, sampler, torch.stack(forms), features, steps=STEPS)
print(f"streamed cache, {m.vals.shape[0]:,} valid tokens   cum {time.time()-t0:.1f}s", flush=True)

for i, (group, k) in enumerate(jobs):
    out = pathlib.Path(f"artifacts/manifolds/composite/{group}/composite_{k:05d}.html")
    out.parent.mkdir(parents=True, exist_ok=True)
    m(i, tokenizer, title=f"composite {k} | min-hoyer {score[k].item():.3f}").write_html(out, include_plotlyjs="cdn")

print(f"done   total {time.time()-t0:.1f}s", flush=True)
