"""Find which tokens dominate composite 65 and look for a pattern.

    uv run python workspace/transient/find_outliers.py
"""
import torch
from einops import einsum, repeat
from transformers import AutoTokenizer

from autoencoders import Autoencoder
from autoencoders.utils.cache import CachedSampler

COMPOSITE = 65
TOPK = 50
WINDOW = 6                                                                 # tokens of context on each side of the firing

torch.set_grad_enabled(False)

ae = Autoencoder.load("Qwen/Qwen3-0.6B-Base", "mixed", version=2, layer=18,
                     expansion=12, bottleneck=4, hoyer=0.3).cuda().float()
D, L, R = ae.down.weight.float(), ae.left.weight.float(), ae.right.weight.float()

inds = D[COMPOSITE].abs().argsort(descending=True)[:int((D[COMPOSITE].abs() > 1e-10).sum())]
form = einsum(D[COMPOSITE, inds], L[inds], R[inds], "n, n a, n b -> a b")
form = (0.5 * (form + form.T)).cuda()
print(f"composite {COMPOSITE}: nnz={len(inds)}, ‖B‖_F={form.norm().item():.3f}, "
      f"D[{COMPOSITE}, top]={D[COMPOSITE, inds[:5]].tolist()}")

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base")
sampler = CachedSampler.open("_activations/qwen3-0.6b-l18-mlp", layer=18, hook_target="mlp", device="cuda")

vals, ids, pos, seq_idx, all_seqs = [], [], [], [], []
seq_offset = 0
for acts, batch in sampler:                                                # [B, T, d]
    B, T, _ = acts.shape
    mask = batch["attention_mask"].bool()
    x = ae.preprocess(acts.float())
    v = einsum(x, form, x, "b t a, a c, b t c -> b t")

    position = repeat(torch.arange(T, device=acts.device), "t -> b t", b=B)
    seq    = repeat(torch.arange(B, device=acts.device) + seq_offset, "b -> b t", t=T)

    vals.append(v[mask].cpu())
    ids.append(batch["input_ids"][mask].cpu())
    pos.append(position[mask].cpu())
    seq_idx.append(seq[mask].cpu())
    all_seqs.append(batch["input_ids"].cpu())
    seq_offset += B

vals    = torch.cat(vals)
ids     = torch.cat(ids)
pos     = torch.cat(pos)
seq_idx = torch.cat(seq_idx)
sequences = torch.cat(all_seqs, dim=0)                                     # [N_seq, T]

print(f"\ndistribution of |xᵀBx| over {vals.numel():,} tokens:")
for q in (0.5, 0.9, 0.99, 0.999, 0.9999):
    print(f"  q{q:7.4f}: {vals.abs().quantile(q).item():.3f}")
print(f"  max:    {vals.abs().max().item():.3f}")

print(f"\ntop-{TOPK} outliers by |xᵀBx|:")
print(f"{'rank':>4}  {'val':>8s}  {'pos':>3s}  {'tok_id':>6s}  token")
order = vals.abs().argsort(descending=True)[:TOPK]
for rank, i in enumerate(order):
    print(f"{rank + 1:>4}  {vals[i].item():+8.3f}  {pos[i].item():>3d}  {ids[i].item():>6d}  "
          f"{tokenizer.convert_ids_to_tokens(ids[i].item())!r}")

print(f"\nposition stats over top-{TOPK}: min={pos[order].min().item()}, "
      f"median={int(pos[order].median().item())}, max={pos[order].max().item()}")

unique_ids = ids[order].unique()
print(f"unique token ids in top-{TOPK}: {len(unique_ids)} distinct of {TOPK}")
counts = torch.bincount(ids[order])
for tok_id in counts.argsort(descending=True)[:5]:
    if counts[tok_id] == 0:
        break
    print(f"  {counts[tok_id].item():>3d}× {tokenizer.convert_ids_to_tokens(tok_id.item())!r}")

print(f"\ncontext for top-10 firings (window of ±{WINDOW} tokens, [→TOK←] marks the firing):")
for k, i in enumerate(order[:10]):
    s, p = seq_idx[i].item(), pos[i].item()
    lo, hi = max(0, p - WINDOW), min(sequences.size(1), p + WINDOW + 1)
    toks = tokenizer.convert_ids_to_tokens(sequences[s, lo:hi].tolist())
    toks[p - lo] = f"[→{toks[p - lo]}←]"
    print(f"  rank {k+1:>2} | val {vals[i].item():+7.2f} | seq {s:>4} pos {p:>3} | "
          f"{''.join(toks).replace('Ġ', ' ')}")
