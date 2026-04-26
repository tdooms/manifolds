"""Decide between two hypotheses for the off-centre manifold of composite K:

  (A) cloud is genuinely centred on the eigvec axes; the offset I see is just μ,
      the activation centroid in d_model space, projecting onto those eigvecs.
  (B) cloud sits in a single quadrant — projections (e_k · x) for k=0,1,2 are
      one-signed across the data, not just shifted.

Reports per top eigvec: mean, std, |mean|/std, fraction>0, plus a sanity check
that mean(e_k · x) = e_k · μ. Also reports each top constituent feature's axis
(l_j + r_j)/||·|| projection so you can compare arrow direction vs cloud direction.

    uv run python workspace/transient/test_offset.py 3737
"""
import sys

import torch
from einops import einsum

from autoencoders import Autoencoder
from autoencoders.utils import CachedSampler

K = int(sys.argv[1]) if len(sys.argv) > 1 else 3737
N_BATCHES = 32

torch.set_grad_enabled(False)
ae = Autoencoder.load("Qwen/Qwen3-0.6B-Base", "mixed", layer=18,
                     expansion=12, bottleneck=4, hoyer=0.3).cuda().float()
sampler = CachedSampler.open("_activations/qwen3-0.6b-l18-mlp",
                             layer=ae.config.layer, hook_target=ae.config.hook_target)
D = ae.down.weight.float().cuda()
L = ae.left.weight.float().cuda()
R = ae.right.weight.float().cuda()

nnz = int((D[K].abs() > 1e-10).sum().item())
ind = D[K].abs().argsort(descending=True)[:nnz]
sym = einsum(D[K, ind].float(), L[ind], R[ind], "n, n a, n b -> a b")
form = 0.5 * (sym + sym.T)
eigvals, eigvecs = torch.linalg.eigh(form)
top_inds = eigvals.abs().topk(3).indices
basis = eigvecs[:, top_inds]                                            # (d_model, 3)

mu_sum = torch.zeros(L.size(1), device="cuda")
projs = []
n = 0
for _, (acts, batch) in zip(range(N_BATCHES), sampler):
    mask = batch["attention_mask"].bool()
    mask[:, 0] = False                                                  # match renderer: drop attention sink
    x = acts.float().flatten(0, -2)[mask.flatten()]
    x = x * x.pow(2).mean(-1, keepdim=True).rsqrt()
    mu_sum += x.sum(0)
    n += x.shape[0]
    projs.append(einsum(x, basis, "t a, a k -> t k").cpu())

mu = (mu_sum / n).cpu()
projs = torch.cat(projs)
mu_proj = einsum(mu, basis.cpu(), "a, a k -> k")

print(f"composite {K} | n={n:,} pos≥1 tokens | d_model={mu.numel()} | sphere radius √d = {mu.numel()**0.5:.2f}")
print(f"‖μ‖ = {mu.norm().item():.2f}  →  μ sits at {mu.norm().item()/mu.numel()**0.5:.2%} of the sphere radius")
print()
print("for each top eigvec e_k of B:")
print(f"  k  λ_k       mean(e_k·x)   std(e_k·x)   |mean|/std   frac(>0)   e_k·μ (sanity)")
for k in range(3):
    m, s = projs[:, k].mean().item(), projs[:, k].std().item()
    frac_pos = (projs[:, k] > 0).float().mean().item()
    print(f"  {k}  {eigvals[top_inds[k]].item():+.4f}   {m:+9.3f}    {s:8.3f}    {abs(m)/max(s,1e-9):8.3f}   {frac_pos:.3f}      {mu_proj[k].item():+.3f}")

print()
print("constituent feature axes (l_j+r_j)/||·|| × sign(D[K,j]) projected onto top-3 basis:")
top = ind[:nnz]
axes = (L[top] + R[top])
axes = axes / axes.norm(dim=-1, keepdim=True)
axes_proj = einsum(axes.cpu(), basis.cpu(), "n a, a k -> n k") * D[K, top].sign().cpu().unsqueeze(-1)
print(f"  j      D[K,j]    proj e_0   proj e_1   proj e_2   ‖proj‖")
for ji, j in enumerate(top.tolist()):
    p = axes_proj[ji].tolist()
    print(f"  {j:5d}  {D[K, j].item():+.3f}    {p[0]:+8.4f}   {p[1]:+8.4f}   {p[2]:+8.4f}   {axes_proj[ji].norm().item():.4f}")

vals_top3 = einsum(projs**2, eigvals[top_inds].cpu(), "t k, k -> t")
print()
print(f"reconstructed x^T B x from top-3 axes only: mean={vals_top3.mean():+.3f}  std={vals_top3.std():.3f}  frac>0={(vals_top3>0).float().mean():.3f}")
